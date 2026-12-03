from pathlib import Path

import pytest

from talkingportrait_mlx.config import DEFAULT_CONFIG_PATH, load_config


def test_default_yaml_loads():
    cfg = load_config()
    assert DEFAULT_CONFIG_PATH.exists()
    assert cfg.runtime.fps == 25
    assert cfg.runtime.source_max_dim == 1280
    assert cfg.lipsync.batch_size == 8
    assert cfg.lipsync.quantization == "fp16"
    assert cfg.lipsync.patch_size == 256
    assert cfg.motion.profile == "quality"
    assert cfg.blend.upper_boundary_ratio == 0.5
    assert cfg.blend.expand == 1.5
    assert cfg.ui.host == "127.0.0.1"
    assert cfg.ui.port == 7860
    assert cfg.ui.share is False
    assert cfg.motion.lip_retargeting is False


def test_cli_overrides_quant_and_paths(tmp_path: Path):
    source = tmp_path / "face.png"
    audio = tmp_path / "speech.wav"
    source.write_bytes(b"x")
    audio.write_bytes(b"x")
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        mode="motion_lip",
        musetalk_quant="q4",
        fps=20,
        output=tmp_path / "out.mp4",
    )
    cfg.validate_inputs()
    assert cfg.lipsync.quantization == "q4"
    assert "q4" in cfg.lipsync.weights_repo
    assert cfg.runtime.fps == 20
    assert cfg.output == tmp_path / "out.mp4"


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
