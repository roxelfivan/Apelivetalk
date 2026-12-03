"""MuseTalk-style 256×256 crop from landmarks.

Adapted from dahai80/musetalk-mlx FaceCropper / derive_face_bbox (Apache-2.0)
and TMElyralab MuseTalk preprocessing.
"""

from __future__ import annotations

import cv2
import numpy as np

from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("face.crop")

PATCH = 256
MIN_CROP = 32


def derive_face_bbox(face_lm: np.ndarray, upperbondrange: int = 0):
    """Axis-aligned crop box from landmarks.

    68-pt MuseTalk/DWPose uses landmark 29 as the half-face line. Other counts
    (LivePortrait 106, 5-pt Haar seeds) fall back to min/max + half-face split.
    """
    if face_lm is None:
        return None
    lm = np.asarray(face_lm, dtype=np.float32)
    if lm.ndim != 2 or lm.shape[1] < 2 or lm.shape[0] < 5:
        return None
    xy = lm[:, :2]
    if lm.shape[0] >= 68:
        idx = 29 if lm.shape[0] > 29 else lm.shape[0] // 2
        half_y = int(xy[idx, 1])
        if upperbondrange != 0:
            half_y = upperbondrange + half_y
        y_max = int(np.max(xy[:, 1]))
        half_face_dist = y_max - half_y
        upper_bond = max(0, half_y - half_face_dist)
        x1 = int(np.min(xy[:, 0]))
        x2 = int(np.max(xy[:, 0]))
        y1 = upper_bond
        y2 = y_max
    else:
        x1 = int(np.min(xy[:, 0]))
        y1 = int(np.min(xy[:, 1]))
        x2 = int(np.max(xy[:, 0]))
        y2 = int(np.max(xy[:, 1]))
        pad_x = int(0.15 * max(1, x2 - x1))
        pad_y = int(0.20 * max(1, y2 - y1))
        x1 -= pad_x
        x2 += pad_x
        y1 -= pad_y
        y2 += int(1.1 * pad_y)
    if y2 - y1 <= 0 or x2 - x1 <= 0:
        return None
    return (x1, y1, x2, y2)


class FaceCropper:
    def __init__(self, size: int = PATCH, upperbondrange: int = 0):
        self.size = size
        self.upperbondrange = upperbondrange

    def _center_crop(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        s = min(h, w)
        x0, y0 = (w - s) // 2, (h - s) // 2
        patch = cv2.resize(
            frame_bgr[y0 : y0 + s, x0 : x0 + s],
            (self.size, self.size),
            interpolation=cv2.INTER_AREA,
        )
        return patch, (x0, y0, x0 + s, y0 + s)

    def crop(self, frame_bgr: np.ndarray, landmarks=None):
        """Return (256² BGR patch, bbox xyxy in frame coords)."""
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("empty frame passed to FaceCropper")
        bbox = derive_face_bbox(landmarks, self.upperbondrange) if landmarks is not None else None
        if bbox is None:
            return self._center_crop(frame_bgr)
        x1, y1, x2, y2 = bbox
        h, w = frame_bgr.shape[:2]
        x0, y0 = max(0, x1), max(0, y1)
        x1c, y1c = min(w, x2), min(h, y2)
        if x1c <= x0 or y1c <= y0:
            return self._center_crop(frame_bgr)
        cw, ch = x1c - x0, y1c - y0
        if cw < MIN_CROP or ch < MIN_CROP:
            log.warning("face crop too small %dx%d; center-crop fallback", cw, ch)
            return self._center_crop(frame_bgr)
        crop = frame_bgr[y0:y1c, x0:x1c]
        patch = cv2.resize(crop, (self.size, self.size), interpolation=cv2.INTER_AREA)
        return patch, (x0, y0, x1c, y1c)
