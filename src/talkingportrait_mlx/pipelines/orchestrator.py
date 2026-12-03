"""Top-level pipeline: motion then lip-sync, sequential weight unload."""

from __future__ import annotations

from pathlib import Path

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import PipelineNotReadyError
from talkingportrait_mlx.pipelines.lip_stage import LipSyncStage
from talkingportrait_mlx.pipelines.motion_stage import MotionStage
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("pipeline")


class TalkingPortraitPipeline:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.motion = MotionStage(cfg)
        self.lips = LipSyncStage(cfg)

    def run(self, cfg: AppConfig | None = None) -> Path:
        app = cfg or self.cfg
        app.validate_inputs()
        ensure_ffmpeg()
        log.info(
            "pipeline mode=%s source=%s audio=%s driving=%s (local MLX; not implemented until Phase 1–3)",
            app.mode,
            app.source,
            app.audio,
            app.driving,
        )
        raise PipelineNotReadyError(
            "TalkingPortraitPipeline.run lands in Phase 1–3. "
            "Phase 0 only validates inputs, config, and ffmpeg. "
            "See docs/PLAN.md."
        )
