"""Mask-based paste-back of a 256² generated face.

Adapted from dahai80/musetalk-mlx blending.py and TMElyralab MuseTalk get_image.
Phase 2 uses a lower-face Gaussian / feather mask (no BiSeNet).
"""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=16)
def _feather_mask(h: int, w: int, edge: int = 16) -> np.ndarray:
    edge = max(1, min(edge, h // 4, w // 4))
    vy = np.ones(h, dtype=np.float32)
    vy[:edge] = np.linspace(0.0, 1.0, edge)
    vy[-edge:] = np.linspace(1.0, 0.0, edge)
    vx = np.ones(w, dtype=np.float32)
    vx[:edge] = np.linspace(0.0, 1.0, edge)
    vx[-edge:] = np.linspace(1.0, 0.0, edge)
    return vy[:, None] * vx[None, :]


def _expand_crop_box(face_box, frame_shape, expand: float = 1.5):
    x, y, x1, y1 = face_box
    h, w = frame_shape[:2]
    cx, cy = (x + x1) // 2, (y + y1) // 2
    s = int(max(x1 - x, y1 - y) // 2 * expand)
    return (max(0, cx - s), max(0, cy - s), min(w, cx + s), min(h, cy + s))


def _lower_band(mask: np.ndarray, upper_boundary_ratio: float = 0.5) -> np.ndarray:
    top = int(mask.shape[0] * upper_boundary_ratio)
    out = np.zeros_like(mask)
    out[top:, :] = mask[top:, :]
    return out


def paste_back(
    frame_bgr: np.ndarray,
    face: np.ndarray,
    bbox,
    *,
    upper_boundary_ratio: float = 0.5,
    expand: float = 1.5,
) -> np.ndarray:
    """Paste generated face into frame. bbox is (x1, y1, x2, y2)."""
    if len(bbox) != 4:
        raise ValueError(f"bbox must be (x1,y1,x2,y2), got {bbox}")
    x, y, x1, y1 = [int(v) for v in bbox]
    if x1 <= x or y1 <= y:
        return frame_bgr
    face = np.asarray(face)
    out = frame_bgr.copy()
    crop_box = _expand_crop_box(bbox, frame_bgr.shape, expand=expand)
    x_s, y_s, x_e, y_e = crop_box
    if x_e <= x_s or y_e <= y_s:
        return _paste_feather(out, face, bbox)
    fx, fy = x1 - x, y1 - y
    face_resized = cv2.resize(face, (fx, fy), interpolation=cv2.INTER_LINEAR)
    ox, oy = x - x_s, y - y_s
    p_x0, p_y0 = max(0, ox), max(0, oy)
    p_x1, p_y1 = min(x_e - x_s, ox + fx), min(y_e - y_s, oy + fy)
    if p_x1 <= p_x0 or p_y1 <= p_y0:
        return _paste_feather(out, face, bbox)
    src = face_resized[p_y0 - oy : p_y1 - oy, p_x0 - ox : p_x1 - ox]
    dst = out[y_s + p_y0 : y_s + p_y1, x_s + p_x0 : x_s + p_x1]
    if src.shape[:2] != dst.shape[:2]:
        return _paste_feather(out, face, bbox)
    alpha = np.ones(src.shape[:2], dtype=np.float32)
    alpha = _lower_band(alpha, upper_boundary_ratio)
    k = max(1, int(0.1 * alpha.shape[0] // 2) * 2 + 1)
    alpha = cv2.GaussianBlur(alpha, (k, k), 0)
    m = _feather_mask(src.shape[0], src.shape[1])
    a = np.clip(alpha * m, 0.0, 1.0)[..., None]
    blended = src.astype(np.float32) * a + dst.astype(np.float32) * (1.0 - a)
    out[y_s + p_y0 : y_s + p_y1, x_s + p_x0 : x_s + p_x1] = blended.astype(np.uint8)
    return out


def _paste_feather(frame_bgr: np.ndarray, face: np.ndarray, bbox) -> np.ndarray:
    frame_bgr = frame_bgr.copy()
    x, y, x1, y1 = [int(v) for v in bbox]
    ph, pw = face.shape[:2]
    fx, fy = x1 - x, y1 - y
    resized = cv2.resize(face, (fx, fy), interpolation=cv2.INTER_LINEAR) if (fx, fy) != (pw, ph) else face
    x0, y0 = max(x, 0), max(y, 0)
    x1c, y1c = min(x1, frame_bgr.shape[1]), min(y1, frame_bgr.shape[0])
    if x1c <= x0 or y1c <= y0:
        return frame_bgr
    sub = resized[y0 - y : y1c - y, x0 - x : x1c - x]
    m = _feather_mask(sub.shape[0], sub.shape[1])[..., None]
    roi = frame_bgr[y0:y1c, x0:x1c].astype(np.float32)
    frame_bgr[y0:y1c, x0:x1c] = (sub.astype(np.float32) * m + roi * (1 - m)).astype(np.uint8)
    return frame_bgr
