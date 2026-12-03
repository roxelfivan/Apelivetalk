from talkingportrait_mlx.webui import iter_download_progress


def test_iter_download_progress_updates_bar(monkeypatch, tmp_path):
    def fake_prefetch(dest, *, motion, musetalk, quant, progress=None):
        assert motion is True
        assert musetalk is False
        if progress:
            progress(0.0, "starting")
            progress(0.42, "Motion: file 1")
            progress(1.0, "saved")
        return {
            "summary": f"Folder: {dest}\nMotion (LivePortrait): ready\nMuseTalk: missing",
        }

    monkeypatch.setattr("talkingportrait_mlx.webui.prefetch_to_dir", fake_prefetch)
    frames = list(iter_download_progress(str(tmp_path), True, False, "fp16"))
    assert frames[0][0] == 0
    percents = [p for p, _ in frames]
    assert 42 in percents or max(percents) >= 42
    assert frames[-1][0] == 100
    assert "Motion" in frames[-1][1]
