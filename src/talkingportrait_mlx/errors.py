"""User-facing errors for missing tools, faces, weights, and unfinished stages."""


class TalkingPortraitError(RuntimeError):
    """Base error for TalkingPortraitMLX."""


class MissingFFmpegError(TalkingPortraitError):
    """ffmpeg is not on PATH. Required for muxing audio into the output video."""


class NoFaceDetectedError(TalkingPortraitError):
    """No usable face was found in the source image or video frame."""


class MissingWeightsError(TalkingPortraitError):
    """MLX runtime weights are missing from the local cache or checkpoint dir."""


class PipelineNotReadyError(TalkingPortraitError):
    """Called a pipeline stage that is not implemented yet (Phase 0 scaffold)."""
