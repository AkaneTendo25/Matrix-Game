"""Optional validation with two isolated offline renders and a horizontal MP4 comparison."""
import subprocess
import sys

import imageio_ffmpeg


def preview(cfg, folder, model_dir, checkpoint):
    common = [sys.executable, "-m", "matrix_game.cli", "render", "--scene", cfg.scene,
              "--dtype", cfg.precision, "--resources", cfg.resources, "--model-dir", str(model_dir), "--checkpoint", str(checkpoint),
              "--preset", cfg.preset, "--input", cfg.eval_input, "--seed", str(cfg.seed)]
    for key, values in (("--steps", cfg.raw_steps), ("--first-steps", cfg.raw_first_steps)):
        if values:
            common.extend([key, ",".join(str(v) for v in values if v)])
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", cfg.eval_input]
    for name in ("base", "adapted"):
        dest = folder / name
        extra = ["--lora_path", str(folder / "lora.safetensors")] if name == "adapted" else []
        subprocess.run(common + ["--output", str(dest)] + extra, check=True)
        command.extend(["-i", str(dest / "rendered.mp4")])
    graph = ("[0:v]scale=864:480:force_original_aspect_ratio=increase,crop=864:480,setsar=1[c];"
             "[c][1:v][2:v]hstack=inputs=3:shortest=1")
    subprocess.run(command + ["-filter_complex", graph, "-an", "-pix_fmt", "yuv420p",
                              str(folder / "comparison.mp4")], check=True)
