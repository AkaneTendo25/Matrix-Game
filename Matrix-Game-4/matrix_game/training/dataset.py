from pathlib import Path

from safetensors import safe_open
from torch.utils.data import Dataset


class PairDataset(Dataset):
    def __init__(self, directory, vae_backend, control_backend=None, *, allow_mock=True, max_latents=None):
        self.paths = sorted(Path(directory).glob("*.safetensors"))
        if not self.paths:
            raise ValueError(f"No cached pairs in {directory}")
        self.metadata = []
        for path in self.paths:
            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata() or {}
                if (meta.get("vae_backend") != vae_backend or
                        meta.get("control_vae_backend", meta.get("vae_backend")) != (control_backend or vae_backend)):
                    raise ValueError(f"vae_backend mismatch in {path}")
                if not allow_mock and meta.get("mock") == "true":
                    raise ValueError("Mock encodings cannot train a release checkpoint")
                shapes = {k: f.get_slice(k).get_shape() for k in f.keys()}
                shape = shapes["target_latent"]
                if (shape[0] < 1 or shape[1:] != [48, 30, 54] or shapes["control_latent"] != shape
                        or shapes["sink_latent"] != [1, 48, 30, 54]
                        or shapes["prompt_embeds"] != [512, 4096]):
                    raise ValueError(f"Invalid cached shapes in {path}")
                if max_latents is not None and shape[0] > max_latents:
                    raise ValueError(
                        f"Clip in {path} has {shape[0]} latents, exceeding single-window limit {max_latents}"
                    )
                self.metadata.append(meta)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with safe_open(str(self.paths[index]), framework="pt") as f:
            return {k: f.get_tensor(k) for k in f.keys()}
