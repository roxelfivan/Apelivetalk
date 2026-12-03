# Adapted from dahai80/fusion-mlx musetalk_mlx (Apache-2.0).
# MuseTalk 1.5 MLX neural core only (UNet / VAE / Whisper).
"""Lazy export so importing this package does not load MLX until inference."""

from __future__ import annotations

__all__ = ["MuseTalkPipeline"]


def __getattr__(name: str):
    if name == "MuseTalkPipeline":
        from .pipeline_mlx import MuseTalkPipeline

        return MuseTalkPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
