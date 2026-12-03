"""ffmpeg discovery and audio mux helpers (CPU / local only)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from talkingportrait_mlx.errors import MissingFFmpegError


def ensure_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise MissingFFmpegError(
            "ffmpeg not found on PATH. Install it locally (e.g. `brew install ffmpeg`) "
            "and retry. TalkingPortraitMLX does not upload media to a remote service."
        )
    return path


def mux_audio(video_path: Path, audio_path: Path, output_path: Path) -> Path:
    """Copy video, encode audio as AAC, trim to the shorter stream."""
    ffmpeg = ensure_ffmpeg()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path
