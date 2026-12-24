import json

import imageio_ffmpeg
from PIL import Image
import pytest
import torch

from matrix_game.training.cli import main
from matrix_game.training.dataset import PairDataset


@pytest.mark.parametrize("backend", ["wan", "taehv"])
def test_cache(tmp_path, backend):
    writer = imageio_ffmpeg.write_frames(str(tmp_path / "clip.mp4"), (32, 32), fps=12)
    writer.send(None)
    for i in range(6):
        writer.send(bytes([30*i]) * (32*32*3))
    writer.close()
    Image.new("RGB", (32, 32), "red").save(tmp_path / "sink.png")
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(json.dumps(dict(control="clip.mp4", target="clip.mp4", sink="sink.png", prompt="sky")))
    samples = []
    for folder in ("a", "b"):
        out = tmp_path / folder
        main(["cache-latents", "--manifest", str(manifest), "--output", str(out),
              "--mock-encoders", "--vae-backend", backend])
        ds = PairDataset(out, backend)
        assert ds.metadata[0]["vae_backend"] == backend and float(ds.metadata[0]["fps"]) == 12
        assert ds.metadata[0]["resolution"] == "480x864"
        samples.append(ds[0])
    x, y = samples
    assert x["control_latent"].shape == x["target_latent"].shape == (2, 48, 30, 54)
    assert x["sink_latent"].shape == (1, 48, 30, 54)
    assert x["prompt_embeds"].shape == (512, 4096)
    assert all(torch.equal(x[k], y[k]) for k in x)
    with pytest.raises(ValueError, match="vae_backend"):
        PairDataset(out, "wan" if backend == "taehv" else "taehv")
