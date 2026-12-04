from pathlib import Path

import pytest

from talkingportrait_mlx.config import DEFAULT_CONFIG_PATH, load_config


def test_default_yaml_loads():
    cfg = load_config()
    assert DEFAULT_CONFIG_PATH.exists()
    assert cfg.runtime.fps == 25
    assert cfg.talkinghead.head_motion == 1.0
    assert cfg.talkinghead.gestures == "auto"
    assert cfg.talkinghead.emotion is None
    assert cfg.talkinghead.weights_repo == "ampixa/talkinghead"
    assert cfg.motion.profile == "quality"
    assert cfg.ui.host == "127.0.0.1"
    assert cfg.ui.port == 7860
    assert cfg.ui.share is False
    assert cfg.motion.lip_retargeting is False


def test_cli_overrides_talkinghead_and_paths(tmp_path: Path):
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    source.write_bytes(b"x")
    audio.write_bytes(b"x")
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        mode="motion_lip",
        head_motion=0.5,
        gestures="none",
        emotion="happy",
        fps=20,
        output=tmp_path / "out.mp4",
    )
    cfg.validate_inputs()
    assert cfg.talkinghead.head_motion == 0.5
    assert cfg.talkinghead.gestures == "none"
    assert cfg.talkinghead.emotion == "happy"
    assert cfg.runtime.fps == 20
    assert cfg.output == tmp_path / "out.mp4"


def test_motion_lip_requires_audio_not_driving(tmp_path: Path):
    source = tmp_path / "face.png"
    source.write_bytes(b"x")
    cfg = load_config(None, source=source, mode="motion_lip")
    with pytest.raises(ValueError, match="audio"):
        cfg.validate_inputs()


def test_motion_cli_overrides(tmp_path: Path):
    source = tmp_path / "face.png"
    driving = tmp_path / "d.mp4"
    source.write_bytes(b"x")
    driving.write_bytes(b"x")
    cfg = load_config(
        None,
        source=source,
        driving=driving,
        mode="motion",
        animation_region="pose",
        driving_option="pose-friendly",
        relative_motion=False,
        profile="speed",
    )
    cfg.validate_inputs()
    assert cfg.motion.animation_region == "pose"
    assert cfg.motion.driving_option == "pose-friendly"
    assert cfg.motion.relative_motion is False
    assert cfg.motion.profile == "speed"


def test_lip_only_requires_audio(tmp_path: Path):
    source = tmp_path / "face.png"
    source.write_bytes(b"x")
    cfg = load_config(None, source=source, mode="lip_only")
    with pytest.raises(ValueError, match="audio"):
        cfg.validate_inputs()


def test_missing_source_file(tmp_path: Path):
    cfg = load_config(None, source=tmp_path / "missing.jpg", audio=tmp_path / "a.wav", mode="lip_only")
    with pytest.raises(FileNotFoundError):
        cfg.validate_inputs()
