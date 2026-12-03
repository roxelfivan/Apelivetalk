"""Top-level pipeline: motion then lip-sync, sequential weight unload."""

from __future__ import annotations

import gc
from pathlib import Path

import cv2

from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.pipelines.lip_stage import LipSyncStage
from talkingportrait_mlx.pipelines.motion_stage import MotionStage
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg, extract_audio_wav, mux_audio
from talkingportrait_mlx.utils.logging import get_logger
from talkingportrait_mlx.utils.video import is_video, iter_video_bgr, video_fps, write_rgb_video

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
            return self._run_lip_only(app)
        if app.mode == "motion_lip":
            return self._run_motion_lip(app)
        raise ValueError(f"unknown mode: {app.mode}")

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

    def _iter_source_rgb(self, source: Path, n: int):
        from talkingportrait_mlx.utils.video import is_image

        if is_image(source):
            bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"could not read source image: {source}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            for _ in range(n):
                yield rgb
            return
        frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in iter_video_bgr(source)]
        if not frames:
            raise FileNotFoundError(f"no frames in source video: {source}")
        for i in range(n):
            yield frames[i % len(frames)]

    def _iter_video_rgb(self, path: Path):
        for bgr in iter_video_bgr(path):
            yield cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def _speech_audio(self, app: AppConfig) -> Path:
        if app.audio is not None:
            return app.audio
        if app.driving is None:
            raise ValueError("motion_lip needs --audio or a driving clip with an audio track")
        wav = app.output.with_name(app.output.stem + "_from_driving.wav")
        log.info("extracting speech from driving video %s", app.driving)
        return extract_audio_wav(app.driving, wav)

    def _run_lip_only(self, app: AppConfig) -> Path:
        from talkingportrait_mlx.lipsync.audio_features import expected_frame_count, load_wav_16k

        fps = app.runtime.fps
        wav = load_wav_16k(app.audio)
        n = min(expected_frame_count(len(wav), fps), max(1, int(app.runtime.max_seconds * fps)))
        frames = self._iter_source_rgb(app.source, n)
        out_frames = self.lips.refine(frames, app.audio, fps)
        raw_video = app.output.with_name(app.output.stem + "_lip_raw.mp4")
        write_rgb_video(out_frames, raw_video, fps)
        self.lips.unload()
        app.output.parent.mkdir(parents=True, exist_ok=True)
        mux_audio(raw_video, app.audio, app.output)
        raw_video.unlink(missing_ok=True)
        log.info("wrote %s", app.output)
        return app.output

    def _run_motion_lip(self, app: AppConfig) -> Path:
        fps = app.runtime.fps
        if app.driving is not None and is_video(app.driving):
            fps = int(round(video_fps(app.driving, default=float(fps)))) or fps
        speech = self._speech_audio(app)
        log.info("motion_lip: LivePortrait paste-back, then unload, then MuseTalk on those frames")
        motion_frames = self.motion.generate_frames(app.driving, app.audio, fps)
        motion_raw = app.output.with_name(app.output.stem + "_motion_raw.mp4")
        write_rgb_video(motion_frames, motion_raw, fps)
        self.motion.unload()
        gc.collect()
        lip_frames = self.lips.refine(self._iter_video_rgb(motion_raw), speech, fps)
        lip_raw = app.output.with_name(app.output.stem + "_lip_raw.mp4")
        write_rgb_video(lip_frames, lip_raw, fps)
        self.lips.unload()
        gc.collect()
        app.output.parent.mkdir(parents=True, exist_ok=True)
        mux_audio(lip_raw, speech, app.output)
        lip_raw.unlink(missing_ok=True)
        motion_raw.unlink(missing_ok=True)
        if speech != app.audio:
            speech.unlink(missing_ok=True)
        log.info("wrote %s", app.output)
        return app.output
