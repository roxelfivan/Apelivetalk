from talkingportrait_mlx.webui import (
    banner_markdown,
    error_summary_markdown,
    field_label,
    media_requirements,
    missing_media_messages,
    mode_help_text,
    normalize_emotion,
    normalize_gestures,
    normalize_mode,
    normalize_region,
    weights_needed,
)


def test_normalize_mode_accepts_label_or_code():
    assert normalize_mode("Head + lips") == "motion_lip"
    assert normalize_mode("motion_lip") == "motion_lip"
    assert normalize_mode("Lips only") == "lip_only"
    assert normalize_mode("Head only") == "motion"


def test_normalize_gestures_emotion_and_region():
    assert normalize_gestures("No gestures") == "none"
    assert normalize_gestures("auto") == "auto"
    assert normalize_emotion("Happy") == "happy"
    assert normalize_emotion("none") is None
    assert normalize_region("Pose only") == "pose"
    assert normalize_region("all") == "all"


def test_media_requirements_hide_driving_for_speech_modes():
    assert media_requirements("lip_only")["driving"] == "hidden"
    assert media_requirements("motion_lip")["driving"] == "hidden"
    assert media_requirements("motion_lip")["audio"] == "required"
    assert media_requirements("motion")["driving"] == "recommended"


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
    ready = banner_markdown("motion_lip", {"motion": True, "talkinghead": True})
    assert "Models are on this Mac" in ready
    missing = banner_markdown("motion_lip", {"motion": False, "talkinghead": False})
    assert "Download" in missing
    assert "Weights tab" in missing


def test_weights_needed_depends_on_mode():
    info = {"motion": False, "talkinghead": True}
    assert "head-motion" in " ".join(weights_needed("motion", info))
    assert weights_needed("lip_only", info) == []
    assert weights_needed("motion_lip", info) == []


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


def test_dark_mode_palette_stays_readable():
    from talkingportrait_mlx.webui import _APP_CSS, _FORCE_LIGHT_JS

    assert ":root.dark" in _APP_CSS
    assert "--body-text-color: var(--foreground) !important" in _APP_CSS
    assert ".gradio-container .prose" in _APP_CSS
    assert 'body.classList.remove("dark")' in _FORCE_LIGHT_JS
    assert "document.body" in _FORCE_LIGHT_JS
