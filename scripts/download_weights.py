#!/usr/bin/env python3
"""Prefetch local weights. Inference stays on-device."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from talkingportrait_mlx.assets import DEFAULT_MOTION_REPO, DEFAULT_TALKINGHEAD_REPO  # noqa: E402
from talkingportrait_mlx.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download TalkingPortraitMLX weights locally")
    parser.add_argument("--motion-repo", default=DEFAULT_MOTION_REPO)
    parser.add_argument("--skip-motion", action="store_true")
    parser.add_argument("--skip-talkinghead", action="store_true")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path.home() / "TalkingPortraitMLX" / "checkpoints",
        help="Write snapshots into this folder (liveportrait_mlx/ + talkinghead/). "
        "Also saved as TPM_CHECKPOINT_DIR for later runs.",
    )
    args = parser.parse_args()
    setup_logging(logging.INFO)

    if args.skip_motion and args.skip_talkinghead:
        print("Nothing to download (--skip-motion and --skip-talkinghead).")
        return 0

    from talkingportrait_mlx.weights_store import prefetch_to_dir

    info = prefetch_to_dir(
        args.local_dir,
        motion=not args.skip_motion,
        talkinghead=not args.skip_talkinghead,
    )
    print(info["summary"])
    print("Downloads finished. Inference is local; set HF_HUB_OFFLINE=1 to stay offline.")
    print(f"talkinghead repo: {DEFAULT_TALKINGHEAD_REPO}")
    if args.motion_repo != DEFAULT_MOTION_REPO and not args.skip_motion:
        print(f"(custom motion repo requested: {args.motion_repo} — already using default prefetch)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
