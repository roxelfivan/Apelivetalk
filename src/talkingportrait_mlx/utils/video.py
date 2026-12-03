"""Video I/O helpers (OpenCV / ffmpeg, CPU)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def is_video(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_SUFFIXES


def iter_video_bgr(path: Path) -> Iterator[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video: {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()


def video_fps(path: Path, default: float = 25.0) -> float:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
    finally:
        cap.release()
    return fps if fps > 1e-3 else default


def write_rgb_video(frames: Iterable[np.ndarray], path: Path, fps: float) -> Path:
    """Write RGB uint8 frames to an .mp4 (mp4v). Caller may remux with ffmpeg."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    size = None
    for frame in frames:
        rgb = np.asarray(frame)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"expected HxWx3 RGB frame, got {rgb.shape}")
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if writer is None:
            h, w = bgr.shape[:2]
            size = (w, h)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(path), fourcc, float(fps), size)
            if not writer.isOpened():
                raise RuntimeError(f"could not open VideoWriter for {path}")
        if (bgr.shape[1], bgr.shape[0]) != size:
            bgr = cv2.resize(bgr, size)
        writer.write(bgr)
    if writer is None:
        raise ValueError("no frames to write")
    writer.release()
    return path
