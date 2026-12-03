"""Local checkpoint folder: inspect, persist UI path, explicit Hub prefetch.

Downloads run only when the user (or CLI) asks. Generate never fetches Hub files.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

from talkingportrait_mlx.assets import (
    DEFAULT_MOTION_REPO,
    DEFAULT_MUSETALK_REPOS,
    MOTION_ALLOW_PATTERNS,
    MUSETALK_ALLOW_PATTERNS,
    download_snapshot,
)
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("weights")

ProgressFn = Callable[[float, str], None]

SETTINGS_PATH = Path.home() / ".talkingportrait_mlx" / "settings.json"
DEFAULT_CHECKPOINT_DIR = Path.home() / "TalkingPortraitMLX" / "checkpoints"

MOTION_MARKERS = (
    "liveportrait_mlx/appearance_feature_extractor.npz",
    "liveportrait_mlx/motion_extractor.npz",
    "liveportrait_mlx/warping_module.npz",
    "liveportrait_mlx/spade_generator.npz",
    "liveportrait_mlx/stitching.npz",
    "liveportrait_mlx/landmark.npz",
)
MUSETALK_MARKERS = (
    "config.json",
    "unet.safetensors",
    "vae.safetensors",
    "whisper_encoder.safetensors",
)


class _HubTqdm:
    """Duck-typed tqdm so huggingface_hub can report bytes into a 0–1 callback."""

    _callback: ProgressFn | None = None
    _label: str = ""

    def __init__(self, *args, **kwargs):
        self.n = int(kwargs.get("initial") or 0)
        total = kwargs.get("total")
        if total is None and args:
            # tqdm(iterable) or tqdm(None, total=)
            total = kwargs.get("total")
        self.total = int(total or 0)
        self.desc = str(kwargs.get("desc") or "")
        self.disable = bool(kwargs.get("disable", False))
        self._iterable = args[0] if args and not isinstance(args[0], (int, float)) else None
        self._report()

    def _report(self) -> None:
        cb = _HubTqdm._callback
        if cb is None or self.disable:
            return
        frac = (self.n / self.total) if self.total else 0.0
        name = self.desc or "file"
        label = _HubTqdm._label
        prefix = f"{label}: " if label else ""
        if self.total:
            msg = f"{prefix}{name}  {_fmt_bytes(self.n)} / {_fmt_bytes(self.total)}"
        else:
            msg = f"{prefix}{name}  {_fmt_bytes(self.n)}"
        cb(min(1.0, max(0.0, frac)), msg)

    def update(self, n: int = 1):
        self.n += int(n)
        self._report()
        return True

    def close(self):
        self._report()

    def refresh(self):
        self._report()

    def clear(self, *args, **kwargs):
        return None

    def set_description(self, desc=None, refresh=True):
        if desc is not None:
            self.desc = str(desc)
        if refresh:
            self._report()

    def set_description_str(self, desc=None, refresh=True):
        self.set_description(desc, refresh=refresh)

    def set_postfix(self, ordered_dict=None, refresh=True, **kwargs):
        return None

    def set_postfix_str(self, s="", refresh=True):
        return None

    def display(self, msg=None, pos=None):
        return None

    def reset(self, total=None):
        if total is not None:
            self.total = int(total)
        self.n = 0
        self._report()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def __iter__(self):
        if self._iterable is None:
            return iter(())
        for item in self._iterable:
            yield item
            self.update(1)


def _fmt_bytes(n: int) -> str:
    value = float(max(0, n))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{n} B"


def default_checkpoint_dir() -> Path:
    return Path(DEFAULT_CHECKPOINT_DIR)


def load_settings() -> dict:
    if not SETTINGS_PATH.exists():
        return {
            "checkpoint_dir": str(default_checkpoint_dir()),
            "quant": "fp16",
            "download_motion": True,
            "download_musetalk": True,
        }
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("checkpoint_dir", str(default_checkpoint_dir()))
    data.setdefault("quant", "fp16")
    data.setdefault("download_motion", True)
    data.setdefault("download_musetalk", True)
    return data


def save_settings(**updates) -> dict:
    data = load_settings()
    data.update({k: v for k, v in updates.items() if v is not None})
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS_PATH.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def apply_checkpoint_dir(path: str | Path | None) -> Path | None:
    """Point inference at a local folder via TPM_CHECKPOINT_DIR. Empty clears it."""
    if path is None or str(path).strip() == "":
        os.environ.pop("TPM_CHECKPOINT_DIR", None)
        return None
    resolved = Path(str(path)).expanduser().resolve()
    os.environ["TPM_CHECKPOINT_DIR"] = str(resolved)
    return resolved


def musetalk_dir(root: Path) -> Path:
    nested = root / "musetalk"
    if (nested / "config.json").exists() and (nested / "unet.safetensors").exists():
        return nested
    if (root / "config.json").exists() and (root / "unet.safetensors").exists():
        return root
    return nested


def inspect_checkpoint_dir(path: str | Path | None) -> dict:
    root = Path(str(path or "")).expanduser()
    if not str(path or "").strip():
        return {
            "root": "",
            "exists": False,
            "motion": False,
            "musetalk": False,
            "motion_missing": list(MOTION_MARKERS),
            "musetalk_missing": list(MUSETALK_MARKERS),
            "summary": "No folder set.",
        }
    exists = root.is_dir()
    motion_missing = [rel for rel in MOTION_MARKERS if not (root / rel).is_file()]
    lips = musetalk_dir(root) if exists else root / "musetalk"
    musetalk_missing = [rel for rel in MUSETALK_MARKERS if not (lips / rel).is_file()]
    motion_ok = exists and not motion_missing
    lips_ok = exists and not musetalk_missing
    bits = []
    if not exists:
        bits.append(f"Folder does not exist yet: {root}")
    else:
        bits.append(f"Folder: {root}")
        bits.append("Motion (LivePortrait): ready" if motion_ok else "Motion: missing " + ", ".join(motion_missing[:3]))
        bits.append("MuseTalk: ready" if lips_ok else "MuseTalk: missing " + ", ".join(musetalk_missing[:3]))
    return {
        "root": str(root),
        "exists": exists,
        "motion": motion_ok,
        "musetalk": lips_ok,
        "motion_missing": motion_missing,
        "musetalk_missing": musetalk_missing,
        "summary": "\n".join(bits),
    }


def format_status(info: dict) -> str:
    return info.get("summary") or ""


def prefetch_to_dir(
    dest: str | Path,
    *,
    motion: bool = True,
    musetalk: bool = True,
    quant: str = "fp16",
    progress: ProgressFn | None = None,
) -> dict:
    """Download selected snapshots into dest. Caller must opt in (UI button / CLI)."""
    root = Path(dest).expanduser().resolve()
    if not motion and not musetalk:
        raise ValueError("Select Motion and/or MuseTalk before downloading.")
    if quant not in DEFAULT_MUSETALK_REPOS:
        raise ValueError(f"unsupported quantization: {quant}")
    root.mkdir(parents=True, exist_ok=True)

    stages: list[tuple[str, str, tuple[str, ...], Path]] = []
    if motion:
        stages.append(("Motion (LivePortrait)", DEFAULT_MOTION_REPO, MOTION_ALLOW_PATTERNS, root))
    if musetalk:
        lips = root / "musetalk"
        lips.mkdir(parents=True, exist_ok=True)
        stages.append(
            (
                f"MuseTalk ({quant})",
                DEFAULT_MUSETALK_REPOS[quant],
                MUSETALK_ALLOW_PATTERNS,
                lips,
            )
        )

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    def stage_progress(index: int, frac: float, msg: str) -> None:
        if progress is None:
            return
        start = index / len(stages)
        end = (index + 1) / len(stages)
        progress(start + max(0.0, min(1.0, frac)) * (end - start), msg)

    for i, (label, repo, patterns, local_dir) in enumerate(stages):
        if progress:
            progress(i / len(stages), f"{label}: contacting Hugging Face…")
        _HubTqdm._callback = lambda frac, msg, idx=i: stage_progress(idx, frac, msg)
        _HubTqdm._label = label
        try:
            download_snapshot(repo, patterns, local_dir=local_dir, tqdm_class=_HubTqdm)
        finally:
            _HubTqdm._callback = None
            _HubTqdm._label = ""
        if progress:
            progress((i + 1) / len(stages), f"{label}: saved to {local_dir}")

    save_settings(checkpoint_dir=str(root), quant=quant, download_motion=motion, download_musetalk=musetalk)
    apply_checkpoint_dir(root)
    info = inspect_checkpoint_dir(root)
    log.info("prefetch finished: %s", info["summary"].replace("\n", " | "))
    return info
