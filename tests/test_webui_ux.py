from talkingportrait_mlx.webui import (
    banner_markdown,
    error_summary_markdown,
    field_label,
    media_requirements,
    missing_media_messages,
    mode_help_text,
    normalize_mode,
    normalize_quant,
    normalize_region,
    weights_needed,
)


def test_normalize_mode_accepts_label_or_code():
    assert normalize_mode("Head + lips") == "motion_lip"
    assert normalize_mode("motion_lip") == "motion_lip"
    assert normalize_mode("Lips only") == "lip_only"
    assert normalize_mode("Head only") == "motion"


def test_normalize_quant_and_region_labels():
    assert normalize_quant("Smaller RAM (q8)") == "q8"
    assert normalize_quant("fp16") == "fp16"
    assert normalize_region("Pose only") == "pose"
    assert normalize_region("all") == "all"


def test_media_requirements_hide_driving_for_lips_only():
    assert media_requirements("lip_only")["driving"] == "hidden"
    assert media_requirements("lip_only")["audio"] == "required"
    assert media_requirements("motion_lip")["driving"] == "recommended"


def test_missing_media_messages_on_empty_form():
    msgs = missing_media_messages("Head + lips", None, None, None)
    assert any("portrait" in m.lower() for m in msgs)
    assert any("audio" in m.lower() for m in msgs)


def test_missing_media_motion_needs_driver_or_audio():
    msgs = missing_media_messages("motion", "face.png", None, None)
    assert msgs
    assert any("driving" in m.lower() for m in msgs)


def test_lips_only_ok_without_driving():
    assert missing_media_messages("lip_only", "face.png", "a.wav", None) == []


def test_field_label_marks_required():
    assert field_label("Speech audio", "required") == "Speech audio (required)"
    assert "recommended" in field_label("Driving video", "recommended")


def test_mode_help_and_banner():
    assert "still" in mode_help_text("lip_only").lower()
    ready = banner_markdown("motion_lip", {"motion": True, "musetalk": True})
    assert "Models are on this Mac" in ready
    missing = banner_markdown("motion_lip", {"motion": False, "musetalk": False})
    assert "Download" in missing
    assert "Weights tab" in missing


def test_weights_needed_depends_on_mode():
    info = {"motion": False, "musetalk": True}
    assert "head-motion" in " ".join(weights_needed("motion", info))
    assert weights_needed("lip_only", info) == []


def test_build_app_constructs():
    from talkingportrait_mlx.webui import build_app

    demo = build_app()
    assert demo is not None


def test_error_summary_is_persistent_alert():
    html = error_summary_markdown(["Add a portrait image or short video."])
    assert 'role="alert"' in html
    assert "There is a problem" in html
    assert "<" not in error_summary_markdown(["use <script>"]) or "&lt;script&gt;" in error_summary_markdown(
        ["use <script>"]
    )
