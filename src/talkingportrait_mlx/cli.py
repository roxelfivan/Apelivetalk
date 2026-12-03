"""Command-line entry: talking-portrait."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from talkingportrait_mlx.config import (
    ANIMATION_REGIONS,
    DRIVING_OPTIONS,
    MLX_PROFILE_CHOICES,
    AppConfig,
    load_config,
)
from talkingportrait_mlx.errors import TalkingPortraitError
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg
from talkingportrait_mlx.utils.logging import get_logger, setup_logging

log = get_logger("cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="talking-portrait",
        description=(
            "Local talking portrait on Apple Silicon (MLX). "
            "Combines FasterLivePortrait-MLX motion with MuseTalk 1.5 lip-sync. "
            "No cloud inference."
        ),
    )
    parser.add_argument("--source", required=True, type=Path, help="portrait image or short video")
    parser.add_argument("--audio", type=Path, default=None, help="WAV/MP3 speech")
    parser.add_argument("--driving", type=Path, default=None, help="driving video for head motion")
    parser.add_argument(
        "--mode",
        choices=["motion_lip", "lip_only", "motion"],
        default="motion_lip",
        help="motion_lip (default), lip_only, or motion (debug)",
    )
    parser.add_argument("--output", type=Path, default=Path("results/output.mp4"))
    parser.add_argument("--config", type=Path, default=None, help="YAML config overlay")
    parser.add_argument("--musetalk-quant", choices=["fp16", "q8", "q4"], default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--max-seconds", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Local folder with liveportrait_mlx/ and musetalk/ (sets TPM_CHECKPOINT_DIR)",
    )
    parser.add_argument(
        "--animation-region",
        choices=list(ANIMATION_REGIONS),
        default=None,
        help="which driving motion to apply (default all)",
    )
    parser.add_argument(
        "--driving-option",
        choices=list(DRIVING_OPTIONS),
        default=None,
        help="expression-friendly (default) or pose-friendly",
    )
    parser.add_argument(
        "--profile",
        choices=list(MLX_PROFILE_CHOICES),
        default=None,
        help="LivePortrait MLX speed/quality profile (default quality)",
    )
    parser.add_argument(
        "--relative-motion",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="relative driving motion (default on); --no-relative-motion copies absolute pose",
    )
    parser.add_argument(
        "--stitching",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="stitch face back onto source shoulders (default on)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    return load_config(
        args.config,
        source=args.source,
        audio=args.audio,
        driving=args.driving,
        output=args.output,
        mode=args.mode,
        fps=args.fps,
        max_seconds=args.max_seconds,
        musetalk_quant=args.musetalk_quant,
        batch_size=args.batch_size,
        checkpoint_dir=args.checkpoint_dir,
        animation_region=args.animation_region,
        driving_option=args.driving_option,
        relative_motion=args.relative_motion,
        stitching=args.stitching,
        profile=args.profile,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    try:
        cfg = config_from_args(args)
        cfg.validate_inputs()
        ensure_ffmpeg()
        log.info(
            "local run: mode=%s fps=%s quant=%s source=%s",
            cfg.mode,
            cfg.runtime.fps,
            cfg.lipsync.quantization,
            cfg.source,
        )
        TalkingPortraitPipeline(cfg).run()
    except TalkingPortraitError as exc:
        log.error("%s", exc)
        return 2
    except (FileNotFoundError, ValueError) as exc:
        log.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
