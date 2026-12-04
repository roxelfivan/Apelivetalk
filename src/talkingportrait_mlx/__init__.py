"""TalkingPortraitMLX: Ampixa talkinghead (speech) + optional LivePortrait head-only on Apple Silicon."""

from .config import AppConfig, load_config
from .errors import (
    MissingFFmpegError,
    MissingWeightsError,
    NoFaceDetectedError,
    PipelineNotReadyError,
    TalkingPortraitError,
)

__version__ = "0.0.1"

__all__ = [
    "AppConfig",
    "load_config",
    "MissingFFmpegError",
    "MissingWeightsError",
    "NoFaceDetectedError",
    "PipelineNotReadyError",
    "TalkingPortraitError",
    "__version__",
]
