from talkingportrait_mlx.cli import build_parser


def test_parser_required_source():
    parser = build_parser()
    args = parser.parse_args(
        ["--source", "a.jpg", "--audio", "b.wav", "--mode", "motion_lip", "--output", "out.mp4"]
    )
    assert args.source.name == "a.jpg"
    assert args.mode == "motion_lip"
    assert args.musetalk_quant is None


def test_parser_driving_and_quant():
    parser = build_parser()
    args = parser.parse_args(
        ["--source", "a.jpg", "--driving", "d.mp4", "--audio", "b.wav", "--musetalk-quant", "q8"]
    )
    assert args.driving.name == "d.mp4"
    assert args.musetalk_quant == "q8"


def test_parser_motion_knobs():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--source",
            "a.jpg",
            "--animation-region",
            "pose",
            "--driving-option",
            "pose-friendly",
            "--no-relative-motion",
            "--profile",
            "speed",
        ]
    )
    assert args.animation_region == "pose"
    assert args.driving_option == "pose-friendly"
    assert args.relative_motion is False
    assert args.profile == "speed"


def test_parser_checkpoint_dir():
    parser = build_parser()
    args = parser.parse_args(["--source", "a.jpg", "--checkpoint-dir", "/tmp/ckpts"])
    assert str(args.checkpoint_dir).endswith("ckpts")
