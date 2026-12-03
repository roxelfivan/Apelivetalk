import shutil

import pytest

from talkingportrait_mlx.errors import MissingFFmpegError
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg


def test_ensure_ffmpeg_or_skip():
    if shutil.which("ffmpeg"):
        assert "ffmpeg" in ensure_ffmpeg()
    else:
        with pytest.raises(MissingFFmpegError):
            ensure_ffmpeg()
