"""MaskProvider: lower-face Gaussian composite (MVP, no extra weights).

Adapted from TMElyralab MuseTalk `get_image` and dahai80/musetalk-mlx blending.
BiSeNet / fusion-mlx face-parse can replace this later without changing callers.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from talkingportrait_mlx.face.blend import paste_back


class MaskProvider(Protocol):
    def composite(
        self,
        frame_bgr: np.ndarray,
        face: np.ndarray,
        bbox,
        *,
        upper_boundary_ratio: float,
        expand: float,
    ) -> np.ndarray: ...


class LandmarkLowerMask:
    """Expand crop box, keep the lower `upper_boundary_ratio` band, blur, composite."""

    def composite(
        self,
        frame_bgr: np.ndarray,
        face: np.ndarray,
        bbox,
        *,
        upper_boundary_ratio: float = 0.5,
        expand: float = 1.5,
    ) -> np.ndarray:
        return paste_back(
            frame_bgr,
            face,
            bbox,
            upper_boundary_ratio=upper_boundary_ratio,
            expand=expand,
        )


def get_mask_provider(name: str = "landmark_lower") -> MaskProvider:
    if name in {"landmark_lower", "feather", "default", ""}:
        return LandmarkLowerMask()
    if name == "face_parse":
        raise NotImplementedError("BiSeNet face_parse mask is not in the MVP; use landmark_lower")
    return LandmarkLowerMask()
