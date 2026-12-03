# TalkingPortraitMLX

Local talking portrait for **Apple Silicon**: FasterLivePortrait-MLX head/expression motion plus MuseTalk 1.5 MLX lip-sync. Inference uses **MLX on your Mac**. There is no cloud generation API.

**Phase 5** is the localhost Gradio UI: generate progress + logs, result playback, and the same motion knobs as the CLI. See [docs/PLAN.md](docs/PLAN.md).

## Requirements

- Apple Silicon Mac (M-series). **64 GB unified memory preferred.**
- macOS, Python 3.11+, [ffmpeg](https://ffmpeg.org/), [uv](https://docs.astral.sh/uv/).
- Linux/CI can load config and run unit tests; it **cannot** run Metal MLX inference.

```shell
brew install ffmpeg uv
uv sync
```

## Weights (prefetch once, then stay offline)

Files are multi-GB and are **never** downloaded unless you ask.

**UI:** `uv run talking-portrait-ui` → Weights (local drive) → **Download to this folder**.

**CLI:**

```shell
uv run python scripts/download_weights.py --local-dir ~/TalkingPortraitMLX/checkpoints
# optional smaller MuseTalk UNet:
uv run python scripts/download_weights.py --skip-motion --musetalk-quant q8 --local-dir ~/TalkingPortraitMLX/checkpoints
```

- Motion: `ivanfioravanti/FasterLivePortrait-MLX-weights`
- Lips: `mlx-community/MuseTalk-1.5-fp16` (or `q8` / `q4`)

Then:

```shell
export HF_HUB_OFFLINE=1
export TPM_CHECKPOINT_DIR=~/TalkingPortraitMLX/checkpoints
```

## How motion is chosen

There is **no text prompt**. Motion comes from media:

| You provide | What moves |
| --- | --- |
| `--driving` video | Head pose + expression copied from that clip (robust) |
| `--audio` only | JoyVASA invents motion from speech (**experimental**) |
| `--mode lip_only` | Face stays still; only the mouth follows audio |

In `motion_lip`, driving owns the head; `--audio` owns the mouth (LivePortrait lip retargeting is off).

## CLI

Default compose (driving for head, audio for lips):

```shell
uv run talking-portrait \
  --source portrait.jpg \
  --driving driving.mp4 \
  --audio speech.wav \
  --mode motion_lip \
  --checkpoint-dir ~/TalkingPortraitMLX/checkpoints \
  --output results/output.mp4
```

Pose-only from the driver (keep source expression):

```shell
uv run talking-portrait \
  --source portrait.jpg --driving driving.mp4 --audio speech.wav \
  --animation-region pose --driving-option pose-friendly \
  --output results/output.mp4
```

| Flag | Meaning |
| --- | --- |
| `--source` | Portrait image or short video |
| `--audio` | WAV/MP3 (required for `lip_only`; lips in `motion_lip`) |
| `--driving` | Driving video for head motion |
| `--mode` | `motion_lip` (default) \| `lip_only` \| `motion` |
| `--musetalk-quant` | `fp16` \| `q8` \| `q4` |
| `--animation-region` | `all` \| `pose` \| `exp` \| `lip` \| `eyes` |
| `--driving-option` | `expression-friendly` (default) \| `pose-friendly` |
| `--relative-motion` / `--no-relative-motion` | Relative vs absolute driving pose |
| `--stitching` / `--no-stitching` | Stitch face onto source shoulders |
| `--profile` | LivePortrait MLX: `quality` (default) \| `speed` \| `turbo` \| `ultra` |
| `--fps` / `--max-seconds` | Output rate (default 25) and length cap (default 60) |
| `--checkpoint-dir` | Local `liveportrait_mlx/` + `musetalk/` folder |
| `--config` | YAML overlay (`configs/default.yaml`) |

`--mode motion` skips MuseTalk. `--mode lip_only` skips LivePortrait. Output video is muxed with ffmpeg (`-c:a aac -shortest`).

## Localhost UI

```shell
uv run talking-portrait-ui
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Binds **127.0.0.1**, `share=False`. Same pipeline as the CLI.

The UI is split into **Create** (portrait, audio, driving clip, generate) and **Weights** (one-time local download). Modes use plain labels (Head + lips, Lips only, Head only). Generate checks missing files before starting. Motion and quality knobs stay under accordions. Progress, a log, and the result video sit beside the form.

## Expected performance (64 GB Mac)

Approximate, from upstream MLX ports — measure on your machine:

- MuseTalk fp16: ~30+ generated 256² faces/s at batch 8, ~7 GB peak. Use `q8`/`q4` if RAM is tight.
- LivePortrait then **unload** before MuseTalk. Peak for `motion_lip` should stay under ~20–25 GB. Do not keep both UNets resident.
- Comfortable clip length: 10–60 seconds (`--max-seconds`).
- 16/32 GB Macs: prefer `lip_only` or `motion` alone, MuseTalk `q8`, short clips.

## Compromises (MVP)

- Mouth blend is a **landmark lower-face Gaussian**, not BiSeNet face parsing. `MaskProvider` can swap later.
- **JoyVASA** audio-only motion is experimental; a driving video is the reliable path.
- Face I/O is **OpenCV/NumPy** around MLX cores (same as upstream FLP).
- No enhancement / GFPGAN-style net.
- This Linux CI environment cannot run Metal; tests do not load full weights.

## Tests

```shell
uv sync --extra dev
uv run pytest -q
```

## License

Code: MIT. Adapted motion/lip-sync code and **models** keep their own licenses. See [NOTICE.md](NOTICE.md).
