"""Audio path helpers. Whisper feature extraction lands in Phase 2."""

from __future__ import annotations

from pathlib import Path

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def is_audio(path: Path) -> bool:
    return path.suffix.lower() in AUDIO_SUFFIXES
