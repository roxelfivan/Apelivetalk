# TalkingPortraitMLX MVP

Build a torch-free, fully local TalkingPortraitMLX app that composes
FasterLivePortrait-MLX motion with MuseTalk 1.5 MLX lip-sync on Apple Silicon.
Deliver a CLI plus a localhost Gradio UI.

## Context

This is a greenfield package. Both reference stacks already exist and are MLX-native:

- **Motion:** [ivanfioravanti/fasterliveportrait-mlx](https://github.com/ivanfioravanti/fasterliveportrait-mlx) (MIT). Human pipeline in `src/pipelines/faster_live_portrait_pipeline.py`, JoyVASA audio-to-motion in `src/pipelines/joyvasa_audio_to_motion_pipeline.py`, weights `ivanfioravanti/FasterLivePortrait-MLX-weights`.
- **Lips:** mlx-community MuseTalk 1.5 safetensors (`unet` + `vae` + `whisper_encoder`, fp16 / q4 / q8) plus paste-back logic from [dahai80/musetalk-mlx](https://github.com/dahai80/musetalk-mlx) (Apache-2.0). Neural core lives in fusion-mlx (`fusion_mlx.video.MuseTalkPipeline`); **do not** take fusion-mlx or LiveKit as a runtime dependency.

**Local-only runtime:** Inference, face analysis, blending, and video write all run on the Mac. No cloud generation API, no LiveKit, no remote GPU. Hugging Face is used only to **download weights once** into the local cache (`scripts/download_weights.py` or first run). After that the app works offline (`HF_HUB_OFFLINE=1`). Gradio binds to **localhost** (`127.0.0.1`), not a public share link.

**Cloud constraint:** Linux CI / cloud agents cannot execute MLX Metal. Real GPU inference must be verified on an M-series Mac.

## Architecture

```mermaid
flowchart TD
  src["source image or short video"]
  audio["WAV/MP3"]
  driving["driving video"]
  orch["TalkingPortraitPipeline"]
  motion["MotionStage FLP + JoyVASA"]
  lips["LipSyncStage MuseTalk 1.5"]
  blend["Mask paste-back"]
  mux["ffmpeg mux"]
  out["output.mp4"]

  src --> orch
  audio --> orch
  driving --> orch
  orch -->|"motion_lip or audio-only"| motion
  orch -->|"lip_only"| lips
  motion --> lips
  lips --> blend
  blend --> mux
  mux --> out
```

**Default mode `motion_lip`**

1. Resolve driving motion:
   - `--driving video` → FLP motion extractor per frame (`run` / pickle path).
   - `--audio` only → JoyVASA MLX (`gen_motion_sequence`) then FLP `run_with_pkl`.
   - `--driving` + `--audio` → video for head/expression, audio for MuseTalk (best hybrid).
2. Render paste-back frames at source resolution (FLP `flag_pasteback=true`, `quality` profile). Keep `flag_lip_retargeting=false` so MuseTalk owns the mouth.
3. **Unload** LivePortrait/JoyVASA weights (`del` + `mx.metal.clear_cache()`).
4. For each frame: detect/landmarks (FLP MLX face analysis) → MuseTalk 256×256 crop → Whisper chunks `(N, 50, 384)` at 25 fps → single-step UNet t=0 → VAE decode → lower-face mask paste-back.
5. Mux audio with ffmpeg.

**Fallback `lip_only`:** loop source image (or source video frames) as the base; skip FLP warping.

**Memory:** sequential stage loading. Expected peak: FLP ~8–12 GB then MuseTalk fp16 ~7 GB (q4/q8 if needed). Stay under ~20–25 GB. Do not keep both UNets resident by default.

## Folder structure

```
src/talkingportrait_mlx/
  cli.py
  webui.py                    # Gradio localhost UI
  config.py
  assets.py                   # HF snapshot_download (prefetch only)
  errors.py
  pipelines/
    orchestrator.py
    motion_stage.py
    lip_stage.py
  motion/                     # adapted FasterLivePortrait-MLX (human only)
  lipsync/
    pipeline.py
    audio_features.py
    neural/
  face/
    detect.py
    crop.py
    mask.py
    blend.py
  utils/
configs/default.yaml
scripts/download_weights.py
tests/
docs/PLAN.md
NOTICE.md / LICENSE
```

Provenance comments on every adapted file (`Adapted from fasterliveportrait-mlx …` / `Adapted from musetalk-mlx …` / `Adapted from fusion-mlx musetalk_mlx …`).

**Out of MVP:** animal models, LiveKit / realtime streaming, public Gradio share links, Kokoro TTS, multi-face, FastAPI.

## Key interfaces

```python
class MotionStage:
    def prepare_source(self, path: Path) -> None: ...
    def generate_frames(self, driving: Path | None, audio: Path | None, fps: int) -> Iterator[np.ndarray]: ...
    def unload(self) -> None: ...

class LipSyncStage:
    def refine(self, frames: Iterable[np.ndarray], audio: Path, fps: int) -> Iterator[np.ndarray]: ...
    def unload(self) -> None: ...

class TalkingPortraitPipeline:
    def run(self, cfg: AppConfig) -> Path: ...
```

CLI:

```bash
uv run talking-portrait \
  --source portrait.jpg \
  --audio speech.wav \
  --mode motion_lip \
  --output out.mp4
```

Also: `--driving`, `--config`, `--musetalk-quant {fp16,q8,q4}`, `--fps` (default 25), `--max-seconds`.

Localhost UI:

```bash
uv run talking-portrait-ui
# open http://127.0.0.1:7860
```

## Implementation phases

### Phase 0 — Project scaffold (this PR)
- `pyproject.toml`: Python ≥3.11, mlx, numpy, opencv-python, soundfile, huggingface-hub, omegaconf, safetensors, scipy, tqdm, gradio. **No torch.**
- `configs/default.yaml`: resolutions, fps=25, MuseTalk batch, quantization, FLP profile, blend ratios.
- Logging, errors for missing ffmpeg / no face / missing weights.
- `NOTICE.md` for MIT + Apache-2.0 + model licenses.
- CLI and Gradio shells that validate inputs; motion/lip inference lands in later phases.

### Phase 1 — Motion stage (FLP)
- Copy **human** MLX models, crop/paste utils, `FasterLivePortraitPipeline`, JoyVASA, `runtime_assets.py` (rename env prefix to `TPM_`).
- Drop animal, FastAPI, mlx-audio TTS, webcam realtime. Keep a thin Gradio UI that calls the same pipeline as the CLI.
- Wrapper emits paste-back frames + fps.
- CLI `--mode motion` (dev-only) to dump motion-only video for debugging.

### Phase 2 — Lip-sync neural + `lip_only`
- Vendor fusion-mlx **MuseTalk neural subtree only** (UNet/VAE/Whisper + `MuseTalkPipeline.get_latents_for_unet` / `generate_faces`), retarget `from_pretrained` to:
  - `mlx-community/MuseTalk-1.5-fp16` (default)
  - `…-q8` / `…-q4` via config
- Offline Whisper: full-file 16 kHz, slice to 25 fps with 50-frame audio windows (MuseTalk 1.5 convention), not the LiveKit 5 s overlapping windower.
- `lip_only`: landmark crop each frame (or reuse first bbox with light tracking), generate, paste.

### Phase 3 — Compose `motion_lip` + blending
- Orchestrator: motion → unload → lip refine.
- Crop from **paste-back frames** with MuseTalk bbox (not the FLP 512 crop), so mouth geometry matches UNet training.
- Blend: `MaskProvider` with (1) landmark lower-face + Gaussian (MVP default, no extra weights), (2) optional BiSeNet later. Match TMElyralab `get_image`: expand box, keep lower `upper_boundary_ratio`, blur, composite.
- Optional 1-Euro / EMA on bbox to reduce jitter after head motion.

### Phase 4 — CLI, mux, README
- ffmpeg mux (`-shortest`, AAC).
- `scripts/download_weights.py` for both Hub repos.
- README: `uv sync`, ffmpeg, weight download, example commands, **expected 64 GB Mac performance**, sequential memory, Linux CI cannot run Metal.
- Document compromises: OpenCV CPU I/O; landmark mask vs full face-parsing; JoyVASA still experimental; no enhancement net in MVP.

### Phase 5 — Localhost web UI
- Gradio app, launched with `uv run talking-portrait-ui`.
- Bind **`127.0.0.1:7860`** by default. `share=False`. No Gradio public tunnel.
- Controls: upload source image/video, upload audio and/or driving video, mode (`motion_lip` | `lip_only`), output path, Generate. Show progress logs and play the result video in the browser.
- Same `TalkingPortraitPipeline` as the CLI. Processing stays on-device.

### Phase 6 — Tests
- Unit tests: config, bbox/mask math, audio chunk shapes, orchestrator with fake stages, CLI parse.
- Skip weight-backed tests unless env flag + Apple Silicon.

## Compromises to document in README

- Face parsing starts as landmark lower-band mask; BiSeNet/fusion-mlx `#910` is a swap-in `MaskProvider`.
- JoyVASA audio-driven motion is experimental upstream; video driving is the robust motion path.
- FLP still uses NumPy/OpenCV around MLX cores (same as upstream).
- This cloud environment cannot execute MLX Metal; ship with tests that do not require a Mac GPU.

## License hygiene

Copy FLP MIT headers; Apache NOTICE for musetalk-mlx / fusion-mlx excerpts; do not vendor LiveKit or fusion-mlx video-gen (PuLID/LatentSync).
