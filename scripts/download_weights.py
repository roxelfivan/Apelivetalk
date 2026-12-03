#!/usr/bin/env python3
"""Prefetch MLX weights into the local Hugging Face cache. Inference stays on-device."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from talkingportrait_mlx.assets import (  # noqa: E402
    DEFAULT_MOTION_REPO,
    DEFAULT_MUSETALK_REPOS,
    MOTION_ALLOW_PATTERNS,
    MUSETALK_ALLOW_PATTERNS,
    download_snapshot,
)
from talkingportrait_mlx.utils.logging import setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Download TalkingPortraitMLX weights locally")
    parser.add_argument("--motion-repo", default=DEFAULT_MOTION_REPO)
    parser.add_argument("--musetalk-quant", choices=["fp16", "q8", "q4"], default="fp16")
    parser.add_argument("--skip-motion", action="store_true")
    parser.add_argument("--skip-musetalk", action="store_true")
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=None,
        help="Write snapshots into this folder (liveportrait_mlx/ + musetalk/). "
        "Also saved as TPM_CHECKPOINT_DIR for later runs.",
    )
    args = parser.parse_args()
    setup_logging(logging.INFO)
    if args.local_dir is not None:
        from talkingportrait_mlx.weights_store import prefetch_to_dir

        info = prefetch_to_dir(
            args.local_dir,
            motion=not args.skip_motion,
            musetalk=not args.skip_musetalk,
            quant=args.musetalk_quant,
        )
        print(info["summary"])
        print("Downloads finished. Inference is local; set HF_HUB_OFFLINE=1 to stay offline.")
        return 0
    if not args.skip_motion:
        path = download_snapshot(args.motion_repo, MOTION_ALLOW_PATTERNS)
        print(f"motion weights -> {path}")
    if not args.skip_musetalk:
        repo = DEFAULT_MUSETALK_REPOS[args.musetalk_quant]
        path = download_snapshot(repo, MUSETALK_ALLOW_PATTERNS)
        print(f"musetalk weights -> {path}")
    print("Downloads finished. Inference is local; set HF_HUB_OFFLINE=1 to stay offline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
