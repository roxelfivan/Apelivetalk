from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
import soundfile as sf

from talkingportrait_mlx.assets import locate_talkinghead_dir
from talkingportrait_mlx.config import load_config
from talkingportrait_mlx.errors import MissingWeightsError
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline


class FakeTalkingHead:
    def __init__(self):
        self.unloaded = False
        self.still = None

    def prepare(self, source):
        self.source = Path(source)

    def speak(self, audio, output, *, still: bool = False):
        self.still = still
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return out

    def unload(self):
        self.unloaded = True


def test_lip_only_writes_video(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg may be required to decode audio")
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    cv2.imwrite(str(source), np.zeros((48, 48, 3), dtype=np.uint8))
    sf.write(str(audio), np.zeros(8000, dtype=np.float32), 16000)
    out = tmp_path / "out.mp4"
    cfg = load_config(None, source=source, audio=audio, mode="lip_only", output=out, fps=25)
    fake = FakeTalkingHead()
    pipe = TalkingPortraitPipeline(cfg, talkinghead=fake)
    result = pipe.run()
    assert result == out
    assert out.exists() and out.stat().st_size > 0
    assert fake.still is True
    assert fake.unloaded is True


def test_talkinghead_missing_weights_no_download(monkeypatch, tmp_path):
    monkeypatch.delenv("TPM_ALLOW_WEIGHT_DOWNLOAD", raising=False)
    monkeypatch.delenv("AMPIXA_TH_WEIGHTS", raising=False)
    monkeypatch.setenv("TPM_CHECKPOINT_DIR", str(tmp_path / "empty"))
    cfg = load_config()
    with pytest.raises(MissingWeightsError, match="talkinghead"):
        locate_talkinghead_dir(cfg)
