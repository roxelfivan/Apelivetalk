"""Motion stage wrapper around FasterLivePortrait-MLX + JoyVASA (Phase 1)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import PipelineNotReadyError


class MotionStage:
    """Source appearance + driving / JoyVASA motion → paste-back frames.

    Adapted from ivanfioravanti/fasterliveportrait-mlx (Phase 1).
    """

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg

    def prepare_source(self, path: Path) -> None:
        raise PipelineNotReadyError(
            "MotionStage.prepare_source is implemented in Phase 1 "
            "(FasterLivePortrait-MLX human pipeline)."
        )

    def generate_frames(
        self,
        driving: Path | None,
        audio: Path | None,
        fps: int,
    ) -> Iterator[np.ndarray]:
        raise PipelineNotReadyError(
            "MotionStage.generate_frames is implemented in Phase 1."
        )
        yield  # pragma: no cover — keeps the annotation as a generator

    def unload(self) -> None:
        return
