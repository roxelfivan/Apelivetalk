"""Top-level pipeline: motion then lip-sync, sequential weight unload."""

from __future__ import annotations

from pathlib import Path

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.errors import PipelineNotReadyError
from talkingportrait_mlx.pipelines.lip_stage import LipSyncStage
from talkingportrait_mlx.pipelines.motion_stage import MotionStage
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg, mux_audio
from talkingportrait_mlx.utils.logging import get_logger
from talkingportrait_mlx.utils.video import is_video, video_fps, write_rgb_video

log = get_logger("pipeline")


class TalkingPortraitPipeline:
    def __init__(self, cfg: AppConfig, motion: MotionStage | None = None, lips: LipSyncStage | None = None) -> None:
        self.cfg = cfg
        self.motion = motion or MotionStage(cfg)
        self.lips = lips or LipSyncStage(cfg)

    def run(self, cfg: AppConfig | None = None) -> Path:
        app = cfg or self.cfg
        app.validate_inputs()
        ensure_ffmpeg()
        log.info(
            "pipeline mode=%s source=%s audio=%s driving=%s",
            app.mode,
            app.source,
            app.audio,
            app.driving,
        )
        if app.mode == "motion":
            return self._run_motion_only(app)
        if app.mode == "lip_only":
            raise PipelineNotReadyError(
                "lip_only lands in Phase 2 (MuseTalk 1.5 MLX). Use --mode motion for head motion."
            )
        raise PipelineNotReadyError(
            "motion_lip lands in Phase 3. Use --mode motion for LivePortrait-only output."
        )

    def _run_motion_only(self, app: AppConfig) -> Path:
        fps = app.runtime.fps
        if app.driving is not None and is_video(app.driving):
            fps = int(round(video_fps(app.driving, default=float(fps)))) or fps
        frames = self.motion.generate_frames(app.driving, app.audio, fps)
        raw_video = app.output.with_name(app.output.stem + "_motion_raw.mp4")
        write_rgb_video(frames, raw_video, fps)
        self.motion.unload()
        app.output.parent.mkdir(parents=True, exist_ok=True)
        if app.audio is not None:
            mux_audio(raw_video, app.audio, app.output)
            raw_video.unlink(missing_ok=True)
        elif app.driving is not None:
            try:
                mux_audio(raw_video, app.driving, app.output)
                raw_video.unlink(missing_ok=True)
            except Exception:
                log.info("driving clip has no usable audio; keeping video-only output")
                raw_video.replace(app.output)
        else:
            raw_video.replace(app.output)
        log.info("wrote %s", app.output)
        return app.output
