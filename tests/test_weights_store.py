from pathlib import Path

import pytest

from talkingportrait_mlx import weights_store
from talkingportrait_mlx.weights_store import (
    apply_checkpoint_dir,
    inspect_checkpoint_dir,
    prefetch_to_dir,
)


def test_inspect_empty_folder(tmp_path: Path):
    info = inspect_checkpoint_dir(tmp_path)
    assert info["exists"] is True
    assert info["motion"] is False
    assert info["talkinghead"] is False
    assert "missing" in info["summary"].lower() or "Motion" in info["summary"]


def test_inspect_populated_folder(tmp_path: Path):
    for rel in weights_store.MOTION_MARKERS:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    lips = tmp_path / "talkinghead"
    (lips / "MANIFEST.json").parent.mkdir(parents=True, exist_ok=True)
    (lips / "MANIFEST.json").write_text("{}", encoding="utf-8")
    (lips / "common").mkdir(parents=True, exist_ok=True)
    (lips / "coreml").mkdir(parents=True, exist_ok=True)
    (lips / "coreml" / "dummy.mlmodelc").write_bytes(b"x")
    (lips / "web").mkdir(parents=True, exist_ok=True)
    (lips / "web" / "motion_extractor.onnx").write_bytes(b"x")
    info = inspect_checkpoint_dir(tmp_path)
    assert info["motion"] is True
    assert info["talkinghead"] is True
    assert "ready" in info["summary"]


def test_apply_checkpoint_dir(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("TPM_CHECKPOINT_DIR", raising=False)
    applied = apply_checkpoint_dir(tmp_path)
    assert applied == tmp_path.resolve()
    import os

    assert os.environ["TPM_CHECKPOINT_DIR"] == str(tmp_path.resolve())
    apply_checkpoint_dir("")
    assert "TPM_CHECKPOINT_DIR" not in os.environ


def test_save_and_load_settings(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(weights_store, "SETTINGS_PATH", tmp_path / "settings.json")
    weights_store.save_settings(checkpoint_dir=str(tmp_path / "ckpts"), download_talkinghead=True)
    data = weights_store.load_settings()
    assert data["checkpoint_dir"].endswith("ckpts")
    assert data["download_talkinghead"] is True


def test_prefetch_requires_a_bundle(tmp_path: Path):
    with pytest.raises(ValueError, match="Motion and/or talkinghead"):
        prefetch_to_dir(tmp_path, motion=False, talkinghead=False)


def test_prefetch_calls_snapshot_with_local_dir(monkeypatch, tmp_path: Path):
    calls = []

    def fake_snapshot(repo, patterns, local_dir=None, tqdm_class=None):
        calls.append({"repo": repo, "local_dir": Path(local_dir), "tqdm": tqdm_class})
        if tqdm_class is not None:
            bar = tqdm_class(total=100, desc="coreml/file")
            bar.update(50)
            bar.close()
        return Path(local_dir)

    def fake_prefetch_pack(dest, *, repo=None, tqdm_class=None):
        pack = Path(dest)
        pack.mkdir(parents=True, exist_ok=True)
        (pack / "MANIFEST.json").write_text("{}", encoding="utf-8")
        (pack / "common").mkdir(exist_ok=True)
        (pack / "coreml").mkdir(exist_ok=True)
        (pack / "coreml" / "x").write_bytes(b"x")
        (pack / "web").mkdir(exist_ok=True)
        (pack / "web" / "motion_extractor.onnx").write_bytes(b"x")
        calls.append({"repo": repo, "local_dir": pack, "tqdm": tqdm_class, "pack": True})
        return pack

    monkeypatch.setattr(weights_store, "download_snapshot", fake_snapshot)
    monkeypatch.setattr(weights_store, "prefetch_talkinghead_pack", fake_prefetch_pack)
    monkeypatch.setattr(weights_store, "SETTINGS_PATH", tmp_path / "settings.json")
    reports = []
    info = prefetch_to_dir(
        tmp_path / "weights",
        motion=True,
        talkinghead=True,
        progress=lambda frac, msg: reports.append((frac, msg)),
    )
    assert len(calls) == 2
    assert calls[0]["local_dir"] == (tmp_path / "weights").resolve()
    assert calls[1].get("pack") is True
    assert reports
    assert any("talkinghead" in msg or "Motion" in msg for _, msg in reports)
    assert info["root"].endswith("weights")
