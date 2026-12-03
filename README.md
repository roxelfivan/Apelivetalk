# TalkingPortraitMLX

Local-only talking portrait for **Apple Silicon**: FasterLivePortrait-MLX head/expression motion plus MuseTalk 1.5 MLX lip-sync. Inference uses **MLX** on your Mac. There is no cloud generation API.

**Phase 3** composes `--mode motion_lip`: LivePortrait paste-back, unload motion weights, then MuseTalk on those frames. `--mode motion` and `--mode lip_only` remain available. See [docs/PLAN.md](docs/PLAN.md).

**Weights are not downloaded automatically** (they are multi-GB). Prefetch only when you choose to, on a Mac:

- **UI:** open Weights (local drive), set a folder, click **Download to this folder** (progress bar). **Use this folder** points later runs at those files. The path is saved in `~/.talkingportrait_mlx/settings.json`.
- **CLI:**

```shell
uv run python scripts/download_weights.py --local-dir ~/TalkingPortraitMLX/checkpoints
# or Hugging Face cache only:
uv run python scripts/download_weights.py --skip-musetalk
```

Or point `TPM_CHECKPOINT_DIR` / `--checkpoint-dir` at an existing snapshot. Set `TPM_ALLOW_WEIGHT_DOWNLOAD=1` only if you explicitly want Hub fetch at runtime.

## Local-only

| What | Where it runs |
| --- | --- |
| Face detect, motion, lip-sync, blending, mux | Your Mac (MLX + ffmpeg) |
| Gradio UI | `http://127.0.0.1:7860` (`share=False`) |
| Hugging Face | **Weight download only**, once, into the local cache |

After weights are cached:

```shell
export HF_HUB_OFFLINE=1
```

## Requirements

- Apple Silicon Mac (M-series). **64 GB unified memory preferred.**
- macOS, Python 3.11+, [ffmpeg](https://ffmpeg.org/), [uv](https://docs.astral.sh/uv/).
- Linux/CI can load config and run unit tests; it cannot run Metal MLX inference.

```shell
brew install ffmpeg uv
uv sync
```

## Weights (prefetch, then stay offline)

```shell
uv run python scripts/download_weights.py
# optional quantized MuseTalk UNet:
uv run python scripts/download_weights.py --skip-motion --musetalk-quant q8
```

- Motion: `ivanfioravanti/FasterLivePortrait-MLX-weights`
- Lips: `mlx-community/MuseTalk-1.5-fp16` (or `q8` / `q4`)

Override the cache with `TPM_CHECKPOINT_DIR`.

## CLI

```shell
uv run talking-portrait \
  --source portrait.jpg \
  --driving driving.mp4 \
  --audio speech.wav \
  --mode motion_lip \
  --output results/output.mp4
```

| Flag | Meaning |
| --- | --- |
| `--source` | Image or short video |
| `--audio` | WAV/MP3 (required for `lip_only`; used for lips in `motion_lip`) |
| `--driving` | Driving video for head motion |
| `--mode` | `motion_lip` (default) \| `lip_only` \| `motion` (debug) |
| `--musetalk-quant` | `fp16` \| `q8` \| `q4` |
| `--config` | YAML overlay (default `configs/default.yaml`) |

`--mode motion` is LivePortrait only. `--mode lip_only` is MuseTalk on a still/source video. `--mode motion_lip` (default) runs motion, unloads, then lip-sync. Needs local FLP **and** MuseTalk weights. 64 GB unified memory preferred so both stages fit sequentially (~20–25 GB peak).

```shell
uv run talking-portrait \
  --source portrait.jpg \
  --driving driving.mp4 \
  --mode motion \
  --output results/motion.mp4
```

Lip-only (needs local MuseTalk MLX snapshot):

```shell
uv run python scripts/download_weights.py --skip-motion
uv run talking-portrait --source portrait.jpg --audio speech.wav --mode lip_only --output results/lips.mp4
```

Audio-only motion (experimental JoyVASA):

```shell
uv run talking-portrait --source portrait.jpg --audio speech.wav --mode motion --output results/motion.mp4
```

## Localhost UI

```shell
uv run talking-portrait-ui
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). The server binds **127.0.0.1** and does not create a public Gradio share link. Use the Weights accordion to download snapshots to a local folder (with a progress bar) or to load a folder you already have.

## Expected performance (64 GB Mac, later phases)

Approximate, from upstream MLX ports — not measured in Phase 0:

- MuseTalk fp16: ~30+ generated 256² faces/s at batch 8, ~7 GB peak.
- LivePortrait motion: sequential load, then unload before MuseTalk; keep peak under ~20–25 GB.
- Comfortable clip length: 10–60 seconds.

## Tests

```shell
uv sync --extra dev
uv run pytest -q
```

## License

Code: MIT. Adapted motion/lip-sync code and **models** keep their own licenses. See [NOTICE.md](NOTICE.md).
