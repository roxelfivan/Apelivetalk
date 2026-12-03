"""Lip-sync stage wrapper around MuseTalk 1.5 MLX (Phase 2)."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import PipelineNotReadyError


class LipSyncStage:
    """256×256 latent inpainting conditioned on Whisper features, then paste-back.

    Neural core adapted from fusion-mlx musetalk_mlx; blending from
    dahai80/musetalk-mlx / TMElyralab MuseTalk (Phase 2–3).
    """

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def refine(
        self,
        frames: Iterable[np.ndarray],
        audio: Path,
        fps: int,
    ) -> Iterator[np.ndarray]:
        raise PipelineNotReadyError(
            "LipSyncStage.refine is implemented in Phase 2 (MuseTalk 1.5 MLX)."
        )
        yield  # pragma: no cover

    def unload(self) -> None:
        return
