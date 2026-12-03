"""Resolve and optionally download MLX weights into the local Hugging Face cache.

Inference itself is local. Hugging Face is used only to prefetch weights.
Set HF_HUB_OFFLINE=1 after the first download to stay fully offline.
"""

from __future__ import annotations

import os
from pathlib import Path

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import MissingWeightsError
from talkingportrait_mlx.motion.runtime_assets import allow_weight_download
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("assets")

DEFAULT_MOTION_REPO = "ivanfioravanti/FasterLivePortrait-MLX-weights"
DEFAULT_MUSETALK_REPOS = {
    "fp16": "mlx-community/MuseTalk-1.5-fp16",
    "q8": "mlx-community/MuseTalk-1.5-q8",
    "q4": "mlx-community/MuseTalk-1.5-q4",
}

MOTION_ALLOW_PATTERNS = (
    "liveportrait_mlx/*.npz",
    "JoyVASA/motion_generator/motion_generator_hubert_chinese_mlx.npz",
    "JoyVASA/audio_encoder/hubert_chinese_mlx.npz",
    "JoyVASA/motion_template/motion_template.pkl",
)

MUSETALK_ALLOW_PATTERNS = (
    "unet.safetensors",
    "vae.safetensors",
    "whisper_encoder.safetensors",
    "config.json",
)


def checkpoint_override() -> Path | None:
    raw = os.environ.get("TPM_CHECKPOINT_DIR")
    return Path(raw).expanduser() if raw else None


def download_snapshot(
    repo_id: str,
    allow_patterns: tuple[str, ...],
    local_dir: Path | None = None,
    *,
    tqdm_class=None,
) -> Path:
    """Explicit prefetch used by scripts/download_weights.py and the UI download button."""
    from huggingface_hub import snapshot_download

    log.info("prefetch weights from Hugging Face Hub (one-time): %s", repo_id)
    kwargs = {
        "repo_id": repo_id,
        "repo_type": "model",
        "allow_patterns": list(allow_patterns),
        "max_workers": 1,
    }
    if local_dir is not None:
        dest = Path(local_dir)
        dest.mkdir(parents=True, exist_ok=True)
        kwargs["local_dir"] = str(dest)
    if tqdm_class is not None:
        kwargs["tqdm_class"] = tqdm_class
    try:
        return Path(snapshot_download(**kwargs))
    except TypeError:
        kwargs.pop("tqdm_class", None)
        kwargs.pop("max_workers", None)
        return Path(snapshot_download(**kwargs))


def locate_musetalk_dir(cfg: AppConfig) -> Path:
    """Local MuseTalk MLX dist (config.json + *.safetensors). Never auto-downloads."""
    from huggingface_hub import snapshot_download

    override = checkpoint_override()
    if override is not None:
        for cand in (override / "musetalk", override):
            if (cand / "config.json").exists() and (cand / "unet.safetensors").exists():
                return cand
        raise MissingWeightsError(
            f"No MuseTalk MLX files under {override} (need config.json + unet.safetensors). "
            "Run `uv run python scripts/download_weights.py --skip-motion` on a Mac."
        )
    repo = os.environ.get("TPM_MUSETALK_WEIGHTS_REPO", cfg.lipsync.weights_repo)
    kwargs = {
        "repo_id": repo,
        "repo_type": "model",
        "allow_patterns": list(MUSETALK_ALLOW_PATTERNS),
    }
    try:
        return Path(snapshot_download(**kwargs, local_files_only=True))
    except Exception:
        if allow_weight_download():
            log.info("TPM_ALLOW_WEIGHT_DOWNLOAD=1: fetching %s", repo)
            return Path(snapshot_download(**kwargs))
        raise MissingWeightsError(
            f"MuseTalk MLX weights ({repo}) are not in the local Hugging Face cache. "
            "Run `uv run python scripts/download_weights.py --skip-motion`. "
            "This process will not auto-download multi-GB files."
        ) from None


def maybe_landmark_npz() -> Path | None:
    override = checkpoint_override()
    if override is not None:
        cand = override / "liveportrait_mlx" / "landmark.npz"
        return cand if cand.exists() else None
    return None


def ensure_runtime_assets(cfg: AppConfig, *, download: bool = False) -> dict[str, Path]:
    """Return local directories for motion and MuseTalk weights.

    Default is cache/local-dir only. Pass download=True or set
    TPM_ALLOW_WEIGHT_DOWNLOAD=1 to fetch from Hugging Face.
    """
    roots: dict[str, Path] = {}
    override = checkpoint_override()
    motion_repo = os.environ.get("TPM_MOTION_WEIGHTS_REPO", cfg.motion.weights_repo)
    lips_repo = os.environ.get("TPM_MUSETALK_WEIGHTS_REPO", cfg.lipsync.weights_repo)

    if override is not None:
        motion_dir = override / "liveportrait_mlx"
        lips_dir = override / "musetalk"
        if not motion_dir.exists() or not lips_dir.exists():
            if not download:
                raise MissingWeightsError(
                    f"TPM_CHECKPOINT_DIR={override} is missing liveportrait_mlx/ or musetalk/"
                )
            download_snapshot(motion_repo, MOTION_ALLOW_PATTERNS, local_dir=override)
            download_snapshot(lips_repo, MUSETALK_ALLOW_PATTERNS, local_dir=lips_dir)
        roots["motion"] = override
        roots["lipsync"] = lips_dir
        return roots

    if not download:
        raise MissingWeightsError(
            "Weights are not downloaded yet. Run `uv run python scripts/download_weights.py` "
            "once (requires network), then set HF_HUB_OFFLINE=1 for fully local runs."
        )

    roots["motion"] = download_snapshot(motion_repo, MOTION_ALLOW_PATTERNS)
    roots["lipsync"] = download_snapshot(lips_repo, MUSETALK_ALLOW_PATTERNS)
    return roots
