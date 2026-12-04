"""Local checkpoint folder: inspect, persist UI path, explicit Hub prefetch.

Downloads run only when the user (or CLI) asks. Generate never fetches Hub files.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable

from talkingportrait_mlx.assets import (
    DEFAULT_MOTION_REPO,
    DEFAULT_TALKINGHEAD_REPO,
    MOTION_ALLOW_PATTERNS,
    TALKINGHEAD_ALLOW_PATTERNS,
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

TALKINGHEAD_READY_MARKERS = (
    "MANIFEST.json",
    "common",
    "coreml",
    "web/motion_extractor.onnx",
)


class _HubTqdm:
    """Duck-typed tqdm so huggingface_hub can report bytes into a 0–1 callback."""

    _callback: ProgressFn | None = None
    _label: str = ""

    def __init__(self, *args, **kwargs):
        self.n = int(kwargs.get("initial") or 0)
        total = kwargs.get("total")
        self.total = int(total or 0)
        self.desc = str(kwargs.get("desc") or "")
        self.disable = bool(kwargs.get("disable", False))
        self._iterable = args[0] if args and not isinstance(args[0], (int, float)) else None
        self._start = time.monotonic()
        self._report()

    @property
    def format_dict(self) -> dict:
        elapsed = max(time.monotonic() - self._start, 1e-9)
        rate = (self.n / elapsed) if self.n else None
        return {"n": self.n, "total": self.total, "elapsed": elapsed, "rate": rate}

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
            "download_motion": True,
            "download_talkinghead": True,
        }
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("checkpoint_dir", str(default_checkpoint_dir()))
    data.setdefault("download_motion", True)
    data.setdefault("download_talkinghead", True)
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


def _talkinghead_ready(root: Path) -> bool:
    if not (root / "MANIFEST.json").is_file():
        return False
    if not (root / "common").is_dir() or not (root / "coreml").is_dir():
        return False
    if not any((root / "coreml").rglob("*")):
        return False
    return (root / "web" / "motion_extractor.onnx").is_file()


def talkinghead_dir(root: Path) -> Path:
    nested = root / "talkinghead"
    if _talkinghead_ready(nested):
        return nested
    if _talkinghead_ready(root):
        return root
    return nested


def inspect_checkpoint_dir(path: str | Path | None) -> dict:
    root = Path(str(path or "")).expanduser()
    if not str(path or "").strip():
        return {
            "root": "",
            "exists": False,
            "motion": False,
            "talkinghead": False,
            "motion_missing": list(MOTION_MARKERS),
            "talkinghead_missing": list(TALKINGHEAD_READY_MARKERS),
            "summary": "No folder set.",
        }
    exists = root.is_dir()
    motion_missing = [rel for rel in MOTION_MARKERS if not (root / rel).is_file()]
    lips = talkinghead_dir(root) if exists else root / "talkinghead"
    lips_missing = []
    if not (lips / "MANIFEST.json").is_file():
        lips_missing.append("MANIFEST.json")
    if not (lips / "common").is_dir():
        lips_missing.append("common/")
    if not (lips / "coreml").is_dir():
        lips_missing.append("coreml/")
    if not (lips / "web" / "motion_extractor.onnx").is_file():
        lips_missing.append("web/motion_extractor.onnx")
    motion_ok = exists and not motion_missing
    lips_ok = exists and not lips_missing and _talkinghead_ready(lips)
    bits = []
    if not exists:
        bits.append(f"Folder does not exist yet: {root}")
    else:
        bits.append(f"Folder: {root}")
        bits.append(
            "Motion (LivePortrait): ready"
            if motion_ok
            else "Motion: missing " + ", ".join(motion_missing[:3])
        )
        bits.append(
            "talkinghead: ready" if lips_ok else "talkinghead: missing " + ", ".join(lips_missing[:3])
        )
    return {
        "root": str(root),
        "exists": exists,
        "motion": motion_ok,
        "talkinghead": lips_ok,
        "motion_missing": motion_missing,
        "talkinghead_missing": lips_missing,
        "summary": "\n".join(bits),
    }


def format_status(info: dict) -> str:
    return info.get("summary") or ""


def prefetch_talkinghead_pack(
    dest: Path,
    *,
    repo: str = DEFAULT_TALKINGHEAD_REPO,
    tqdm_class=None,
) -> Path:
    """Download Ampixa talkinghead common/ + coreml/ + web ONNX nets into dest."""
    pack = Path(dest)
    pack.mkdir(parents=True, exist_ok=True)
    if _talkinghead_ready(pack):
        log.info("talkinghead pack already ready at %s", pack)
        return pack
    download_snapshot(
        repo,
        TALKINGHEAD_ALLOW_PATTERNS,
        local_dir=pack,
        tqdm_class=tqdm_class,
    )
    if not _talkinghead_ready(pack):
        raise FileNotFoundError(
            f"talkinghead pack incomplete after download into {pack} "
            "(need MANIFEST.json, common/, coreml/, web/motion_extractor.onnx)"
        )
    return pack


def prefetch_to_dir(
    dest: str | Path,
    *,
    motion: bool = True,
    talkinghead: bool = True,
    progress: ProgressFn | None = None,
) -> dict:
    """Download selected snapshots into dest. Caller must opt in (UI button / CLI)."""
    root = Path(dest).expanduser().resolve()
    if not motion and not talkinghead:
        raise ValueError("Select Motion and/or talkinghead before downloading.")
    root.mkdir(parents=True, exist_ok=True)

    stages: list[tuple[str, str]] = []
    if motion:
        stages.append(("Motion (LivePortrait)", "motion"))
    if talkinghead:
        stages.append(("talkinghead (Core ML)", "talkinghead"))

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

    def stage_progress(index: int, frac: float, msg: str) -> None:
        if progress is None:
            return
        start = index / len(stages)
        end = (index + 1) / len(stages)
        progress(start + max(0.0, min(1.0, frac)) * (end - start), msg)

    for i, (label, kind) in enumerate(stages):
        if progress:
            progress(i / len(stages), f"{label}: contacting Hugging Face…")
        _HubTqdm._callback = lambda frac, msg, idx=i: stage_progress(idx, frac, msg)
        _HubTqdm._label = label
        try:
            if kind == "motion":
                download_snapshot(
                    DEFAULT_MOTION_REPO,
                    MOTION_ALLOW_PATTERNS,
                    local_dir=root,
                    tqdm_class=_HubTqdm,
                )
            else:
                prefetch_talkinghead_pack(
                    root / "talkinghead",
                    repo=DEFAULT_TALKINGHEAD_REPO,
                    tqdm_class=_HubTqdm,
                )
        finally:
            _HubTqdm._callback = None
            _HubTqdm._label = ""
        if progress:
            progress((i + 1) / len(stages), f"{label}: saved")

    save_settings(
        checkpoint_dir=str(root),
        download_motion=motion,
        download_talkinghead=talkinghead,
    )
    apply_checkpoint_dir(root)
    info = inspect_checkpoint_dir(root)
    log.info("prefetch finished: %s", info["summary"].replace("\n", " | "))
    return info
