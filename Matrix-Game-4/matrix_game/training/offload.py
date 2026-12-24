"""Stage immutable block weights and checkpoint inputs independently."""
from contextlib import nullcontext
from functools import partial
from itertools import chain
from weakref import proxy

import torch
from torch import nn


def swap_indices(n, count, h2d):
    if not 0 <= count <= n:
        raise ValueError(f"Cannot swap {count} of {n} blocks")
    if h2d:
        return {(2 * i + 1) * n // (2 * count) for i in range(count)}
    return set(range(n - count, n))


class BlockSwap:
    """Replace frozen attributes, never mutate storage referenced by autograd."""

    def __init__(self, wrapper, device, count, h2d=True):
        blocks = wrapper.model.blocks
        indices = swap_indices(len(blocks), count, h2d)
        self.device = device
        self.h2d = h2d
        self.host = {}
        self.pending = {}
        self.active = {}
        self.last = -1
        self.stream = torch.cuda.Stream(device) if indices and device.type == "cuda" else None
        if self.stream:
            wrapper.register_forward_pre_hook(self.begin)
            for i, block in enumerate(blocks):
                block.register_forward_pre_hook(partial(self.enter, i))
                if i not in indices:
                    continue
                slots = self.host[i] = []
                for module in block.modules():
                    for name, tensor in chain(module.named_parameters(recurse=False),
                                              module.named_buffers(recurse=False)):
                        if tensor.requires_grad or name == "alpha":
                            continue
                        cpu = tensor.detach().pin_memory()
                        if isinstance(tensor, nn.Parameter):
                            cpu = nn.Parameter(cpu, requires_grad=False)
                        setattr(module, name, cpu)
                        slots.append((proxy(module), name, cpu))
                # Non-reentrant checkpoint stops recomputation via an exception.
                block.register_forward_hook(partial(self.leave, i), always_call=True)
        self.place(wrapper)

    def begin(self, wrapper, args):
        self.last = -1

    def place(self, wrapper):
        for slots in self.host.values():
            for module, name, _ in slots:
                setattr(module, name, None)
        try:
            wrapper.to(self.device)
        finally:
            for slots in self.host.values():
                for module, name, cpu in slots:
                    setattr(module, name, cpu)

    def prefetch(self, i):
        if i not in self.host or i in self.pending:
            return
        with torch.cuda.stream(self.stream):
            self.pending[i] = [cpu.to(self.device, non_blocking=True) for _, _, cpu in self.host[i]]

    def enter(self, i, block, args):
        direction = 1 if i > self.last else -1
        self.last = i
        if i in self.host:
            self.prefetch(i)
            current = torch.cuda.current_stream(self.device)
            current.wait_stream(self.stream)
            for (module, name, cpu), gpu in zip(self.host[i], self.pending.pop(i)):
                gpu.record_stream(current)
                self.active[gpu.data_ptr()] = cpu
                if isinstance(cpu, nn.Parameter):
                    gpu = nn.Parameter(gpu, requires_grad=False)
                setattr(module, name, gpu)
        self.prefetch(i + direction)

    def leave(self, i, block, args, output):
        self.active.clear()
        for module, name, cpu in self.host[i]:
            if not self.h2d:
                cpu.copy_(getattr(module, name))
            setattr(module, name, cpu)


def activation_offload(model, enabled, dtype="none", min_bytes=1 << 20, swapped=None):
    if not enabled and swapped is None:
        return nullcontext()
    protected = {t.untyped_storage().data_ptr() for t in chain(model.parameters(), model.buffers())
                 if t.is_cuda}
    fp8 = getattr(torch, "float8_e4m3fn", None) if dtype == "fp8_e4m3" else None

    def pack(t):
        # Without checkpointing, autograd saves weight views (e.g. W.T).
        # Reuse the pinned master instead of retaining a GPU copy until backward.
        if swapped and t.is_cuda:
            master = swapped.get(t.untyped_storage().data_ptr())
            if master is not None:
                view = master.detach().as_strided(t.shape, t.stride(), t.storage_offset())
                return view, None, t.device, t.dtype, None
        if (not enabled or not t.is_cuda or not t.is_floating_point() or t.nbytes < min_bytes
                or t.untyped_storage().data_ptr() in protected):
            return t.detach()
        payload = t
        scale = None
        if fp8 and torch.cuda.get_device_capability(t.device) >= (8, 9):
            try:
                scale = t.abs().amax().float().clamp_min_(1e-12) / 448
                payload = (t.float() / scale).clamp_(-448, 448).to(fp8)
            except (RuntimeError, TypeError):
                scale = None
        host = torch.empty_like(payload, device="cpu", pin_memory=True)
        host.copy_(payload, non_blocking=True)
        # Backward can run on a different stream.
        event = torch.cuda.current_stream(t.device).record_event()
        return host, event, t.device, t.dtype, scale

    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        host, event, device, original, scale = saved
        if event is not None:
            torch.cuda.current_stream(device).wait_event(event)
        value = host.to(device, non_blocking=True)
        return value if scale is None else (value.float() * scale).to(original)

    return torch.autograd.graph.saved_tensors_hooks(pack, unpack)
