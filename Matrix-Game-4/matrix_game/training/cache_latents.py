"""Cache synchronized video pairs. Relative media paths resolve beside the manifest."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path

import imageio_ffmpeg
from PIL import Image
import torch
from safetensors.torch import save_file

from matrix_game.inference.preprocessing import crop_and_resize, frames_to_tensor


def video(path):
    with closing(imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")) as reader:
        info = next(reader)
        frames = [crop_and_resize(Image.frombytes("RGB", info["size"], raw), 480, 864)
                  for raw in reader]
    if not frames:
        raise ValueError(f"Empty video {path}")
    return frames, info["fps"]


class Encoders:
    def __init__(self, args):
        self.mock = args.mock_encoders
        self.vaes = {}
        if self.mock:
            return
        from matrix_game.inference.wrappers import WanTextEncoder
        root = args.model_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        from matrix_game.inference.loader import resolve_dtype
        self.dtype = resolve_dtype(self.device, args.dtype)
        self.text = WanTextEncoder(str(root / "models_t5_umt5-xxl-enc-bf16.pth"),
                                   str(root / "google/umt5-xxl"), low_memory=True).to(self.device, self.dtype).eval()

    def load_vaes(self, args):
        if self.mock:
            return
        from matrix_game.inference.wrappers import WanVAE22Wrapper
        del self.text
        root = args.model_dir
        for backend in {args.vae_backend, args.control_backend}:
            if backend == "wan":
                vae = WanVAE22Wrapper(str(root / "Wan2.2_VAE.pth"))
            else:
                from matrix_game.inference.taehv import TAEHV
                vae = TAEHV(str(args.taehv_path or root / "taew2_2.pth"))
            self.vaes[backend] = vae.to(self.device, self.dtype).eval()

    def prompt(self, text):
        if self.mock:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            return torch.randn(512, 4096, generator=torch.Generator().manual_seed(seed))
        return self.text(text_prompts=[text])["prompt_embeds"][0].cpu()

    def encode(self, frames, backend):
        x = frames_to_tensor(frames)
        if self.mock:
            pooled = torch.nn.functional.avg_pool2d(x, 16)
            chunks = torch.cat([pooled[:1], pooled[1:].reshape(-1, 4, 3, 30, 54).mean(1)])
            gen = torch.Generator().manual_seed(int(backend == "wan"))
            return torch.einsum("oc,tchw->tohw", torch.randn(48, 3, generator=gen), chunks)
        x = x[None].to(self.device, self.dtype)
        vae = self.vaes[backend]
        if backend == "wan":
            return vae.encode_to_latent(x)[0].cpu()
        vae.clear_cache()
        z = vae.encode(x.transpose(1, 2)).latent_dist.mode()
        vae.clear_cache()
        return z[0].transpose(0, 1).cpu()


def arguments(parser):
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "bfloat16", "fp16", "float16", "fp32"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mock-encoders", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=Path("resources/base"))
    parser.add_argument("--taehv-path", type=Path)
    parser.add_argument("--vae-backend", choices=["wan", "taehv"], default="wan")
    parser.add_argument("--control-backend", choices=["wan", "taehv"])


@torch.no_grad()
def cache(args):
    args.control_backend = args.control_backend or args.vae_backend
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.glob("*.safetensors")):
        raise ValueError("Choose an empty cache directory")
    enc = Encoders(args)
    root = args.manifest.parent
    rows = [json.loads(line) for line in args.manifest.read_text(encoding="utf-8").splitlines()]
    # Keep one CPU embedding per distinct prompt and free UMT5 before VAE encoding.
    prompts = {p: enc.prompt(p) for p in dict.fromkeys(row["prompt"] for row in rows)}
    enc.load_vaes(args)
    for i, row in enumerate(rows):
        control, fps = video(root / row["control"])
        target, rate = video(root / row["target"])
        if len(control) != len(target) or abs(rate - fps) > .001:
            raise ValueError(f"Unsynchronized pair at line {i+1}")
        n = 1 + 4 * ((len(control) - 1) // 4)
        with Image.open(root / row["sink"]) as image:
            sink = crop_and_resize(image.convert("RGB"), 480, 864)
        tensors = dict(control_latent=enc.encode(control[:n], args.control_backend),
                       target_latent=enc.encode(target[:n], args.vae_backend),
                       sink_latent=enc.encode([sink], args.vae_backend),
                       prompt_embeds=prompts[row["prompt"]])
        save_file({k: v.contiguous() for k, v in tensors.items()}, str(args.output / f"{i:06}.safetensors"),
                  metadata=dict(vae_backend=args.vae_backend, control_vae_backend=args.control_backend,
                                fps=str(fps), resolution="480x864", mock=json.dumps(enc.mock)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    cache(parser.parse_args(argv))


if __name__ == "__main__":
    main()
