from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile as sf

from talkingportrait_mlx.config import load_config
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


class FakeLips:
    def __init__(self, motion: FakeMotion):
        self.motion = motion
        self.unloaded = False
        self.saw_motion_unloaded = False
        self.n_frames = 0

    def refine(self, frames, audio, fps):
        self.saw_motion_unloaded = self.motion.unloaded
        for frame in frames:
            self.n_frames += 1
            yield np.asarray(frame)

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


def test_motion_lip_unloads_motion_before_lips(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required to mux motion_lip output")
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    driving = tmp_path / "drive.mp4"
    source.write_bytes(b"x")
    driving.write_bytes(b"x")
    sf.write(str(audio), np.zeros(8000, dtype=np.float32), 16000)
    out = tmp_path / "out.mp4"
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        driving=driving,
        mode="motion_lip",
        output=out,
        fps=5,
    )
    motion = FakeMotion(n=3, size=16)
    lips = FakeLips(motion)
    pipe = TalkingPortraitPipeline(cfg, motion=motion, lips=lips)
    result = pipe.run()
    assert result == out
    assert out.exists() and out.stat().st_size > 0
    assert lips.saw_motion_unloaded is True
    assert motion.unloaded is True
    assert lips.unloaded is True
    assert lips.n_frames == 3
