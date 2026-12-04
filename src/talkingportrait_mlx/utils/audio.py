"""Audio path helpers and soundfile-safe decoding."""

from __future__ import annotations

from pathlib import Path

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}

# libsndfile typically cannot open AAC containers; decode these via ffmpeg first.
_FFMPEG_REQUIRED_SUFFIXES = {".m4a", ".aac", ".mp4", ".mov", ".mkv", ".webm", ".m4b"}


def is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_SUFFIXES


def ensure_wav(path: Path, output_wav: Path, sr: int = 16000) -> Path:
    """Return a PCM WAV path that soundfile can read.

    WAV/FLAC are passed through. Other formats (notably ``.m4a`` / AAC) are
    decoded with ffmpeg because libsndfile does not recognise them.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".wav", ".flac"}:
        return path
    from talkingportrait_mlx.utils.ffmpeg import extract_audio_wav

    return extract_audio_wav(path, Path(output_wav), sr=sr)
