"""TalkingPortraitMLX: local LivePortrait motion + MuseTalk 1.5 lip-sync on Apple Silicon."""

from .config import AppConfig, load_config
from .errors import (
    MissingFFmpegError,
    MissingWeightsError,
    NoFaceDetectedError,
    PipelineNotReadyError,
    TalkingPortraitError,
)

__version__ = "0.1.0"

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
