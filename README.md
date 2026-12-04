# TalkingPortraitMLX

**v0.0.1** — Local talking portrait for **Apple Silicon**: [Ampixa talkinghead](https://github.com/Ampixa/talkinghead) (Core ML, photo + speech) plus optional FasterLivePortrait-MLX for **head-only**. There is no cloud generation API.

See [docs/PLAN.md](docs/PLAN.md). Try Ampixa’s own demo: [ampixa.com/talkinghead/demo](https://ampixa.com/talkinghead/demo/).

## Requirements

- Apple Silicon Mac, **macOS 14+** (Core ML path).
- Python 3.11+, [ffmpeg](https://ffmpeg.org/), [uv](https://docs.astral.sh/uv/).
- Linux/CI can load config and run unit tests; it **cannot** run Core ML / Metal inference.

```shell
brew install ffmpeg uv
uv sync
```

## Weights (prefetch once, then stay offline)

~284 MB talkinghead Core ML + ONNX pack. Never downloaded unless you ask.

**UI:** `uv run talking-portrait-ui` → Weights → **Download to this folder**.

**CLI:**

```shell
uv run python scripts/download_weights.py --local-dir ~/TalkingPortraitMLX/checkpoints
# speech-only (skip LivePortrait):
uv run python scripts/download_weights.py --skip-motion --local-dir ~/TalkingPortraitMLX/checkpoints
```

- Speech: `ampixa/talkinghead` (`common/` + `coreml/` + desktop `web/*.onnx`)
- Head-only: `ivanfioravanti/FasterLivePortrait-MLX-weights`

Then:

```shell
export HF_HUB_OFFLINE=1
export TPM_CHECKPOINT_DIR=~/TalkingPortraitMLX/checkpoints
# optional explicit Ampixa path:
export AMPIXA_TH_WEIGHTS=~/TalkingPortraitMLX/checkpoints/talkinghead
```

## Modes

| Mode | What happens |
| --- | --- |
| `motion_lip` (default) | talkinghead owns **head + lips** from photo + audio |
| `lip_only` | talkinghead with `head_motion=0` (still face) |
| `motion` | LivePortrait head-only from driving video (no talkinghead) |

Use a **frontal photo with mouth closed**. Driving video is not used in speech modes.

## CLI

```shell
uv run talking-portrait \
  --source portrait.jpg \
  --audio speech.wav \
  --mode motion_lip \
  --checkpoint-dir ~/TalkingPortraitMLX/checkpoints \
  --output results/output.mp4
```

| Flag | Meaning |
| --- | --- |
| `--source` | Portrait image |
| `--audio` | WAV/MP3 (required for speech modes) |
| `--driving` | Driving video (**motion** mode only) |
| `--mode` | `motion_lip` \| `lip_only` \| `motion` |
| `--head-motion` | 0–1.5 (default 1.0; lip_only forces 0) |
| `--gestures` | `auto` \| `none` |
| `--emotion` | `none` \| `happy` \| `sad` \| … |
| `--checkpoint-dir` | Local `talkinghead/` (+ optional `liveportrait_mlx/`) |

## Localhost UI

```shell
uv run talking-portrait-ui
```

Open [http://127.0.0.1:7860](http://127.0.0.1:7860). Binds **127.0.0.1**, `share=False`.

## Expected performance

Ampixa measures ~36.5 ms/frame on M4 Pro Core ML (~real-time 25 fps). Peak memory ~1.7 GB during `speak()`.

## Tests

```shell
uv sync --extra dev
uv run pytest -q
```

## License

Code: MIT. Ampixa talkinghead and models keep their own licenses (Apache-2.0). See [NOTICE.md](NOTICE.md).
