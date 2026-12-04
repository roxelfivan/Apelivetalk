"""Talking-head stage: Ampixa talkinghead (Core ML on Apple silicon).

Speech modes use Avatar(photo).speak(audio). Weights are local-only via
AMPIXA_TH_WEIGHTS / TPM_CHECKPOINT_DIR.
"""

from __future__ import annotations

import os
from pathlib import Path

from talkingportrait_mlx.assets import locate_talkinghead_dir, point_ampixa_weights
from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("talkinghead")


class TalkingHeadStage:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._avatar = None
        self._source: Path | None = None

    def prepare(self, source: Path) -> None:
        """Load Avatar for a frontal photo (or short source). Face setup ~1–3 s."""
        weights = locate_talkinghead_dir(self.cfg)
        point_ampixa_weights(weights)
        log.info("loading Ampixa talkinghead Avatar from %s (weights=%s)", source, weights)
        from ampixa_talkinghead import Avatar

        renderer = self.cfg.talkinghead.renderer or "auto"
        self._avatar = Avatar(str(source), renderer=renderer)
        self._source = Path(source)

    def speak(self, audio: Path, output: Path, *, still: bool = False) -> Path:
        if self._avatar is None:
            raise RuntimeError("TalkingHeadStage.prepare(source) must be called first")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        th = self.cfg.talkinghead
        head_motion = 0.0 if still else float(th.head_motion)
        gestures = None if th.gestures in ("none", "") else th.gestures
        emotion = th.emotion
        log.info(
            "Avatar.speak audio=%s out=%s head_motion=%s gestures=%s emotion=%s",
            audio,
            output,
            head_motion,
            gestures,
            emotion,
        )
        path = self._avatar.speak(
            str(audio),
            str(output),
            emotion=emotion,
            head_motion=head_motion,
            gestures=gestures,
            seed=int(th.seed),
        )
        return Path(path)

    def unload(self) -> None:
        self._avatar = None
        self._source = None
        # Leave AMPIXA_TH_WEIGHTS set so subsequent prepares stay offline.
        os.environ.pop("AMPIXA_TH_FORCE_DOWNLOAD", None)
