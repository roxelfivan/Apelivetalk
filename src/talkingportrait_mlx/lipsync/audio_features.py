"""16 kHz PCM helpers for MuseTalk Whisper chunking (no librosa)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def load_wav_16k(path: str | Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != 16000:
        gcd = math.gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // gcd, int(sr) // gcd).astype(np.float32)
    return np.asarray(mono, dtype=np.float32)


def expected_frame_count(n_samples: int, fps: int, sr: int = 16000) -> int:
    return max(1, int(math.floor((n_samples / sr) * fps)))
