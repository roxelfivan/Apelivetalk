from pathlib import Path

import numpy as np
import pytest

from talkingportrait_mlx.config import load_config
from talkingportrait_mlx.errors import PipelineNotReadyError
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline


class FakeMotion:
    def __init__(self, n=3, size=16):
        self.unloaded = False
        self.n = n
        self.size = size

    def generate_frames(self, driving, audio, fps):
        for _ in range(self.n):
            yield np.zeros((self.size, self.size, 3), dtype=np.uint8)

    def unload(self):
        self.unloaded = True


def test_motion_mode_writes_video(tmp_path: Path):
    source = tmp_path / "face.png"
    driving = tmp_path / "drive.mp4"
    source.write_bytes(b"x")
    driving.write_bytes(b"x")
    out = tmp_path / "out.mp4"
    cfg = load_config(None, source=source, driving=driving, mode="motion", output=out, fps=5)
    fake = FakeMotion()
    pipe = TalkingPortraitPipeline(cfg, motion=fake, lips=None)
    result = pipe.run()
    assert result == out
    assert out.exists() and out.stat().st_size > 0
    assert fake.unloaded is True


def test_motion_lip_still_pending(tmp_path: Path):
    source = tmp_path / "face.png"
    audio = tmp_path / "a.wav"
    source.write_bytes(b"x")
    audio.write_bytes(b"x")
    cfg = load_config(None, source=source, audio=audio, mode="motion_lip")
    pipe = TalkingPortraitPipeline(cfg, motion=FakeMotion(), lips=None)
    with pytest.raises(PipelineNotReadyError, match="Phase 3"):
        pipe.run()
