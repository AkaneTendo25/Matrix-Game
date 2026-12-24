<h1 align="center">Matrix-Game 4.0</h1>
<h3 align="center">Skywork AI</h3>
<p align="center">Streaming Neural Rendering for Playable Games</p>

<p align="center">
  <a href="https://matrix-game-v4-0.github.io/page/">Project Website</a> |
  <a href="https://arxiv.org/abs/2610.27999">Technical Report</a> |
  <a href="https://huggingface.co/Skywork/Matrix-Game-4.0">Models &amp; Game Assets</a> |
  <a href="Matrix-Game-4">Code &amp; Quick Start</a> |
  <a href="#previous-versions">Previous Versions</a>
</p>

**Matrix-Game** is Skywork AI's series of open-source interactive world models.
**Matrix-Game 4.0** combines executable game engines with a causal video model:
the engine handles gameplay, physics and player input, while the model transforms
low-poly RGB frames into detailed visuals through streaming neural rendering.

https://github.com/user-attachments/assets/4ded08da-1309-43c9-9662-6e2f2b3fbb41

## News

- **October 16, 2026:** Optimized inference for [RTX 5080](Matrix-Game-4/README.md#rtx-5080) and [RTX 5070 Ti](Matrix-Game-4/README.md#rtx-5070-ti) is now available. With fixed prompts and SageAttention, model throughput reaches up to **67 FPS on RTX 5080** and **58 FPS on RTX 5070 Ti** at 864 x 480 (steady state, excluding video I/O).
- **October 16, 2026:** The Matrix-Game 4.0 [technical report](https://arxiv.org/abs/2610.27999) is now available.
- **October 15, 2026:** [RTX 5090 optimized inference](Matrix-Game-4/README.md#rtx-5090) is now available, with FP8 linear layers, fused kernels, CUDA graphs and an optional SageAttention backend.
- **October 15, 2026:** Released **Matrix-Game 4.0**. [Inference, browser demo and game source code](Matrix-Game-4) are now available, with model weights and game assets for Medieval Castle, Ancient Egypt and City Racing on [Hugging Face](https://huggingface.co/Skywork/Matrix-Game-4.0).
- **March 27, 2026:** Released [Matrix-Game 3.0](Matrix-Game-3), a real-time streaming interactive world model with long-horizon memory.
- **August 12, 2025:** Released [Matrix-Game 2.0](Matrix-Game-2), an interactive world foundation model for real-time long video generation.
- **May 12, 2025:** Released [Matrix-Game 1.0](Matrix-Game-1), the first open-source release of the Matrix-Game series.

## Matrix-Game 4.0

- **Engine-grounded gameplay:** game logic and physical state remain in an executable engine, separate from neural rendering.
- **Streaming generation:** a causal, few-step video model renders successive chunks conditioned on low-poly RGB and text prompts.
- **Three scene models:** Medieval Castle and Ancient Egypt for third-person shooting, and City Racing for driving.

Start with the [v4 README](Matrix-Game-4/README.md) for installation, resource
downloads, offline rendering and the online browser demo. The release includes
the three native games and single-GPU inference paths for A100, RTX 5090,
RTX 5080 and RTX 5070 Ti.

| Scene | Model Weights |
| --- | --- |
| Medieval Castle | [fps-castle](https://huggingface.co/Skywork/Matrix-Game-4.0/tree/main/fps-castle) |
| Ancient Egypt | [fps-egypt](https://huggingface.co/Skywork/Matrix-Game-4.0/tree/main/fps-egypt) |
| City Racing | [driving_game](https://huggingface.co/Skywork/Matrix-Game-4.0/tree/main/driving_game) |

Game assets, sink images and inference configuration files are included in the
[Hugging Face repository](https://huggingface.co/Skywork/Matrix-Game-4.0).
See the [project website](https://matrix-game-v4-0.github.io/page/) for demos and
the broader project overview.

## Training

Run LoRA fine-tuning from `Matrix-Game-4` (Python 3.11–3.13; optional `bitsandbytes` for `adamw8bit`):

```bash
cd Matrix-Game-4
python -m pip install -e '.[training]'
```

Prepare a JSONL manifest (`control`, `target`, `sink`, `prompt` per line; paths relative to the manifest) with base weights in `resources/models/<scene>/model.safetensors`:

```bash
matrix-game-train cache-latents --manifest pairs.jsonl --output cache/castle --vae-backend wan --dtype auto
matrix-game-train train-lora --config configs/training/castle_restyle_colab_16g.yaml --steps 100 --save-every 25
matrix-game-train train-lora --config configs/training/castle_restyle_colab_16g.yaml --steps 100 --resume runs/castle_colab_16g/step-25
matrix-game-train export-merged --checkpoint resources/models/castle/model.safetensors --lora runs/castle_colab_16g/step-100/lora.safetensors --output merged.safetensors
```

Render with a trained LoRA (pass `--sink-image` matching the styled training sink):

```bash
matrix-game render --scene castle --preset realtime --dtype auto --resources resources \
  --input control.mp4 --sink-image sink_restyle.png \
  --lora_path runs/castle_colab_16g/step-100/lora.safetensors --output outputs/restyle
```

| Target | Config (`Matrix-Game-4/configs/training/`) | Frozen weights | CPU blocks |
| --- | --- | --- | --- |
| 16 GB (T4) | `castle_restyle_colab_16g.yaml` / `racing_restyle_colab_16g.yaml` | ConvRot INT8 | 12 |
| 24 GB (L4 / RTX 3090) | `castle_restyle_24g.yaml` | ConvRot INT8 | 4 |
| 32+ GB (A100 / RTX 5090) | `castle_restyle_5090.yaml` / `racing_restyle_5090.yaml` | BF16 | 0 |

- **Clips:** up to 20 latents (77 frames) for `kv_only` (`castle`, `ancient-egypt`), 21 latents (81 frames) for `first_frame` (`racing`).
- **Racing:** cache with `--vae-backend taehv --output cache/racing`.
- **Precision:** `--dtype auto` picks FP16+GradScaler below SM80 (`--dit-runtime native`, `--preset realtime` on 16 GB GPUs), BF16 on SM80+, FP32 on CPU.

## Previous Versions

Earlier implementations remain available in their original directories:

- [Matrix-Game 3.0](Matrix-Game-3): streaming interaction with long-horizon memory.
- [Matrix-Game 2.0](Matrix-Game-2): real-time interactive long video generation.
- [Matrix-Game 1.0](Matrix-Game-1): the first Matrix-Game world model.

## Citation

If you use Matrix-Game 4.0 in your research, please cite:

```bibtex
@misc{zhang2026matrixgame40harnessingvideo,
      title={Matrix-Game 4.0: Harnessing Video Models for Real-Time Playable Game Worlds},
      author={Jihai Zhang and Runjia Qian and Kaiqin Kong and Biao Jiang and Puyi Wang and Siru Chen and Tianle Li and Guanjie Chen and Junyi Wu and Chubin Chen and Yuanhang Li and Kaichen Huang and Haobo Zhang and Yangguang Li and Wei Yu and Guibin Chen and Yu Cheng and Yahui Zhou},
      year={2026},
      eprint={2610.27999},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2610.27999},
}
```

## License

Matrix-Game 4.0 is released under **Apache-2.0**; see the
[v4 license](Matrix-Game-4/LICENSE).
Third-party components and assets retain their respective licenses.
Earlier versions retain their existing license terms; see the repository's
[MIT license](LICENSE) and the notices within each version directory.
