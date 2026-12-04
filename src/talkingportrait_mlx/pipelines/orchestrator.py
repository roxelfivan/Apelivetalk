"""Top-level pipeline: Ampixa talkinghead for speech; LivePortrait for head-only."""

from __future__ import annotations

import gc
from pathlib import Path

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.pipelines.motion_stage import MotionStage
from talkingportrait_mlx.pipelines.talkinghead_stage import TalkingHeadStage
from talkingportrait_mlx.utils.audio import ensure_wav
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg, extract_audio_wav, mux_audio
from talkingportrait_mlx.utils.logging import get_logger
from talkingportrait_mlx.utils.video import is_video, video_fps, write_rgb_video

log = get_logger("pipeline")


class TalkingPortraitPipeline:
    def __init__(
        self,
        cfg: AppConfig,
        motion: MotionStage | None = None,
        talkinghead: TalkingHeadStage | None = None,
    ) -> None:
        self.cfg = cfg
        self.motion = motion or MotionStage(cfg)
        self.talkinghead = talkinghead or TalkingHeadStage(cfg)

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
            return self._run_talkinghead(app, still=True)
        if app.mode == "motion_lip":
            if app.driving is not None:
                log.warning(
                    "motion_lip ignores --driving; Ampixa talkinghead owns head motion "
                    "(video dubbing is experimental upstream)"
                )
            return self._run_talkinghead(app, still=False)
        raise ValueError(f"unknown mode: {app.mode}")

    def _run_talkinghead(self, app: AppConfig, *, still: bool) -> Path:
        speech = self._speech_audio(app)
        log.info(
            "talkinghead: Avatar(%s) speak still=%s",
            app.source,
            still,
        )
        self.talkinghead.prepare(app.source)  # type: ignore[arg-type]
        out = self.talkinghead.speak(speech, app.output, still=still)
        self.talkinghead.unload()
        gc.collect()
        if app.audio is not None and speech != app.audio:
            speech.unlink(missing_ok=True)
        log.info("wrote %s", out)
        return out

    def _run_motion_only(self, app: AppConfig) -> Path:
        fps = app.runtime.fps
        if app.driving is not None and is_video(app.driving):
            fps = int(round(video_fps(app.driving, default=float(fps)))) or fps
        speech = self._speech_audio(app) if app.audio is not None else None
        frames = self.motion.generate_frames(app.driving, speech, fps)
        raw_video = app.output.with_name(app.output.stem + "_motion_raw.mp4")
        write_rgb_video(frames, raw_video, fps)
        self.motion.unload()
        app.output.parent.mkdir(parents=True, exist_ok=True)
        if speech is not None:
            mux_audio(raw_video, speech, app.output)
            raw_video.unlink(missing_ok=True)
            if app.audio is not None and speech != app.audio:
                speech.unlink(missing_ok=True)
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

    def _speech_audio(self, app: AppConfig) -> Path:
        """Return a soundfile-readable WAV (ffmpeg-convert m4a/aac/etc.)."""
        if app.audio is not None:
            wav = app.output.with_name(app.output.stem + "_speech.wav")
            out = ensure_wav(Path(app.audio), wav)
            if out != Path(app.audio):
                log.info("decoded speech audio via ffmpeg: %s -> %s", app.audio, out)
            return out
        if app.driving is not None:
            wav = app.output.with_name(app.output.stem + "_speech.wav")
            extract_audio_wav(app.driving, wav)
            return wav
        raise ValueError("audio is required")
