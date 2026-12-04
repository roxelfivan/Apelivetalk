import logging

from talkingportrait_mlx.webui import _guess_pct, iter_generate, run_pipeline


def test_guess_pct_advances_on_stage_logs():
    assert _guess_pct("loading FasterLivePortrait-MLX human models", 5) >= 25
    assert _guess_pct("unloading LivePortrait / JoyVASA weights", 25) >= 55
    assert _guess_pct("wrote results/out.mp4", 55) >= 95


def test_iter_generate_failure_without_source():
    frames = list(
        iter_generate(
            None,
            None,
            None,
            "motion_lip",
            "results/out.mp4",
            1.0,
            "auto",
            "none",
            "",
            "all",
            "expression-friendly",
            True,
            True,
            "quality",
            25,
            10,
        )
    )
    assert frames[-1][0] is None
    assert frames[-1][1] >= 0
    assert "Failed" in frames[-1][3]


def test_iter_generate_success_streams_logs(monkeypatch, tmp_path):
    out = tmp_path / "out.mp4"
    out.write_bytes(b"mp4")

    def fake_run(*_a, **_k):
        logging.getLogger("talkingportrait_mlx.pipeline").info("talkinghead: Avatar")
        logging.getLogger("talkingportrait_mlx.talkinghead").info("loading Ampixa talkinghead Avatar from /tmp")
        logging.getLogger("talkingportrait_mlx.pipeline").info("wrote %s", out)
        return str(out)

    monkeypatch.setattr("talkingportrait_mlx.webui.run_pipeline", fake_run)
    frames = list(
        iter_generate(
            tmp_path / "face.png",
            tmp_path / "a.wav",
            None,
            "lip_only",
            str(out),
            0.0,
            "none",
            "none",
            str(tmp_path),
            "all",
            "expression-friendly",
            True,
            True,
            "quality",
            25,
            8,
        )
    )
    assert frames[-1][0] == str(out)
    assert frames[-1][1] == 100
    assert frames[-1][3] == "done"


def test_run_pipeline_passes_talkinghead_knobs(monkeypatch, tmp_path):
    source = tmp_path / "face.png"
    audio = tmp_path / "a.wav"
    source.write_bytes(b"x")
    audio.write_bytes(b"x")
    seen = {}

    class FakePipe:
        def __init__(self, cfg):
            seen["head_motion"] = cfg.talkinghead.head_motion
            seen["gestures"] = cfg.talkinghead.gestures
            seen["emotion"] = cfg.talkinghead.emotion
            seen["output"] = str(cfg.output)

        def run(self):
            return tmp_path / "out.mp4"

    monkeypatch.setattr("talkingportrait_mlx.webui.TalkingPortraitPipeline", FakePipe)
    monkeypatch.setattr("talkingportrait_mlx.webui.ensure_ffmpeg", lambda: "ffmpeg")
    path = run_pipeline(
        source,
        audio,
        None,
        "lip_only",
        str(tmp_path / "out.mp4"),
        0.8,
        "none",
        "happy",
        "",
        fps=20,
        max_seconds=12,
    )
    assert path.endswith("out.mp4")
    assert seen["head_motion"] == 0.8
    assert seen["gestures"] == "none"
    assert seen["emotion"] == "happy"
