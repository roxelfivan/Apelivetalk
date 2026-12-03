from pathlib import Path
import shutil

import cv2
import numpy as np
import pytest
import soundfile as sf

from talkingportrait_mlx.assets import locate_musetalk_dir
from talkingportrait_mlx.config import load_config
from talkingportrait_mlx.errors import MissingWeightsError
from talkingportrait_mlx.lipsync.audio_features import expected_frame_count
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline


class FakeLips:
    def __init__(self):
        self.unloaded = False

    def refine(self, frames, audio, fps):
        for frame in frames:
            yield np.asarray(frame)

    def unload(self):
        self.unloaded = True


def test_expected_frame_count():
    assert expected_frame_count(16000, 25) == 25
    assert expected_frame_count(8000, 25) == 12


def test_lip_only_writes_video(tmp_path: Path):
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is required to mux lip_only output")
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    cv2.imwrite(str(source), np.zeros((48, 48, 3), dtype=np.uint8))
    sf.write(str(audio), np.zeros(8000, dtype=np.float32), 16000)
    out = tmp_path / "out.mp4"
    cfg = load_config(None, source=source, audio=audio, mode="lip_only", output=out, fps=25)
    fake = FakeLips()
    pipe = TalkingPortraitPipeline(cfg, lips=fake)
    result = pipe.run()
    assert result == out
    assert out.exists() and out.stat().st_size > 0
    assert fake.unloaded is True


def test_musetalk_missing_weights_no_download(monkeypatch, tmp_path):
    monkeypatch.delenv("TPM_ALLOW_WEIGHT_DOWNLOAD", raising=False)
    monkeypatch.setenv("TPM_CHECKPOINT_DIR", str(tmp_path / "empty"))
    cfg = load_config()
    with pytest.raises(MissingWeightsError, match="MuseTalk"):
        locate_musetalk_dir(cfg)
