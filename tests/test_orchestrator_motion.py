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


class FakeTalkingHead:
    def __init__(self):
        self.prepared = None
        self.spoke = None
        self.unloaded = False
        self.still = None

    def prepare(self, source):
        self.prepared = Path(source)

    def speak(self, audio, output, *, still: bool = False):
        self.spoke = Path(audio)
        self.still = still
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        # Minimal mp4-ish bytes so exists checks pass; mux not required here.
        out.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return out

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
    pipe = TalkingPortraitPipeline(cfg, motion=fake, talkinghead=FakeTalkingHead())
    result = pipe.run()
    assert result == out
    assert out.exists() and out.stat().st_size > 0
    assert fake.unloaded is True


def test_motion_lip_uses_talkinghead_not_motion(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg may be required to decode audio")
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    source.write_bytes(b"x")
    sf.write(str(audio), np.zeros(8000, dtype=np.float32), 16000)
    out = tmp_path / "out.mp4"
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        mode="motion_lip",
        output=out,
        fps=5,
    )
    motion = FakeMotion(n=3, size=16)
    th = FakeTalkingHead()
    pipe = TalkingPortraitPipeline(cfg, motion=motion, talkinghead=th)
    result = pipe.run()
    assert result == out
    assert th.prepared == source
    assert th.still is False
    assert th.unloaded is True
    assert motion.unloaded is False  # motion stage unused in speech modes
