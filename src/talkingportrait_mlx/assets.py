"""Resolve and optionally download weights into a local checkpoint folder.

Inference itself is local. Hugging Face is used only to prefetch weights.
Set HF_HUB_OFFLINE=1 / AMPIXA_TH_WEIGHTS after the first download to stay offline.
"""

from __future__ import annotations

import os
from pathlib import Path

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import MissingWeightsError
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("assets")

DEFAULT_MOTION_REPO = "ivanfioravanti/FasterLivePortrait-MLX-weights"
DEFAULT_TALKINGHEAD_REPO = "ampixa/talkinghead"

MOTION_ALLOW_PATTERNS = (
    "liveportrait_mlx/*.npz",
    "JoyVASA/motion_generator/motion_generator_hubert_chinese_mlx.npz",
    "JoyVASA/audio_encoder/hubert_chinese_mlx.npz",
    "JoyVASA/motion_template/motion_template.pkl",
)

# Apple silicon realtime pack: Core ML renderer + ONNX Runtime small nets (web/).
# Skip browser-only web/warp.onnx and web/decoder.onnx (~56 MB).
TALKINGHEAD_ALLOW_PATTERNS = (
    "MANIFEST.json",
    "common/**",
    "coreml/**",
    "web/appearance.onnx",
    "web/hubert_body.onnx",
    "web/hubert_out.onnx",
    "web/lmdm.onnx",
    "web/motion_extractor.onnx",
    "web/stitch.onnx",
)

TALKINGHEAD_READY_MARKERS = (
    "MANIFEST.json",
    "common",
    "coreml",
    "web/motion_extractor.onnx",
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


def _talkinghead_ready(root: Path) -> bool:
    if not (root / "MANIFEST.json").is_file():
        return False
    if not (root / "common").is_dir():
        return False
    if not (root / "coreml").is_dir():
        return False
    # Require at least one file under coreml/
    if not any((root / "coreml").rglob("*")):
        return False
    # Avatar on Apple silicon uses ONNX Runtime nets under web/
    return (root / "web" / "motion_extractor.onnx").is_file()


def point_ampixa_weights(pack: Path) -> None:
    """Point Ampixa talkinghead at a local pack (offline)."""
    resolved = Path(pack).expanduser().resolve()
    os.environ["AMPIXA_TH_WEIGHTS"] = str(resolved)
    log.info("AMPIXA_TH_WEIGHTS=%s", resolved)


def locate_talkinghead_dir(cfg: AppConfig) -> Path:
    """Local Ampixa talkinghead pack (common/ + coreml/ + web/). Never auto-downloads."""
    # Honor an already-configured offline pack.
    env = os.environ.get("AMPIXA_TH_WEIGHTS")
    if env:
        cand = Path(env).expanduser()
        if _talkinghead_ready(cand):
            return cand

    override = checkpoint_override()
    if override is not None:
        for cand in (override / "talkinghead", override):
            if _talkinghead_ready(cand):
                return cand
        raise MissingWeightsError(
            f"No Ampixa talkinghead pack under {override} "
            "(need MANIFEST.json, common/, coreml/, web/motion_extractor.onnx). "
            "Run `uv run python scripts/download_weights.py --skip-motion` on a Mac."
        )

    raise MissingWeightsError(
        "Ampixa talkinghead weights are not configured. "
        "Set TPM_CHECKPOINT_DIR to a folder with talkinghead/ "
        "(MANIFEST.json + common/ + coreml/ + web/), or set AMPIXA_TH_WEIGHTS, "
        "or run `uv run python scripts/download_weights.py`."
    )


def maybe_landmark_npz() -> Path | None:
    override = checkpoint_override()
    if override is not None:
        cand = override / "liveportrait_mlx" / "landmark.npz"
        return cand if cand.exists() else None
    return None


def ensure_runtime_assets(cfg: AppConfig, *, download: bool = False) -> dict[str, Path]:
    """Return local directories for motion and talkinghead weights."""
    roots: dict[str, Path] = {}
    override = checkpoint_override()
    motion_repo = os.environ.get("TPM_MOTION_WEIGHTS_REPO", cfg.motion.weights_repo)

    if override is not None:
        motion_dir = override / "liveportrait_mlx"
        lips_dir = override / "talkinghead"
        if not motion_dir.exists() or not _talkinghead_ready(lips_dir):
            if not download:
                raise MissingWeightsError(
                    f"TPM_CHECKPOINT_DIR={override} is missing liveportrait_mlx/ or talkinghead/"
                )
            download_snapshot(motion_repo, MOTION_ALLOW_PATTERNS, local_dir=override)
            from talkingportrait_mlx.weights_store import prefetch_talkinghead_pack

            prefetch_talkinghead_pack(lips_dir, repo=cfg.talkinghead.weights_repo)
        roots["motion"] = override
        roots["talkinghead"] = lips_dir
        return roots

    if not download:
        raise MissingWeightsError(
            "Weights are not downloaded yet. Run `uv run python scripts/download_weights.py` "
            "once (requires network), then set HF_HUB_OFFLINE=1 for fully local runs."
        )

    roots["motion"] = download_snapshot(motion_repo, MOTION_ALLOW_PATTERNS)
    from talkingportrait_mlx.weights_store import prefetch_talkinghead_pack

    lips = Path.home() / "TalkingPortraitMLX" / "checkpoints" / "talkinghead"
    roots["talkinghead"] = prefetch_talkinghead_pack(lips, repo=cfg.talkinghead.weights_repo)
    return roots
