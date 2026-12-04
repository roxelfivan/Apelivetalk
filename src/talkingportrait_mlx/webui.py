"""Localhost Gradio UI. Binds 127.0.0.1 only; share links are disabled."""

from __future__ import annotations

import argparse
import html
import logging
import os
import queue
import sys
import threading
from pathlib import Path

# Relax macOS GPU watchdog during long MLX inference (display-active machines).
os.environ.setdefault("AGX_RELAX_CDM_CTXSTORE_TIMEOUT", "1")

from talkingportrait_mlx.config import (
    ANIMATION_REGIONS,
    DRIVING_OPTIONS,
    EMOTION_CHOICES,
    GESTURE_CHOICES,
    MLX_PROFILE_CHOICES,
    load_config,
)
from talkingportrait_mlx.errors import PipelineNotReadyError, TalkingPortraitError
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg
from talkingportrait_mlx.utils.logging import get_logger, setup_logging
from talkingportrait_mlx.weights_store import (
    apply_checkpoint_dir,
    default_checkpoint_dir,
    format_status,
    inspect_checkpoint_dir,
    load_settings,
    prefetch_to_dir,
    save_settings,
)

log = get_logger("webui")

_STAGE_HINTS = (
    ("unloading LivePortrait", 55),
    ("loading Ampixa talkinghead", 40),
    ("loading talkinghead", 40),
    ("Avatar.speak", 70),
    ("talkinghead:", 30),
    ("motion_lip:", 20),
    ("loading FasterLivePortrait", 25),
    ("extracting speech", 15),
    ("wrote ", 95),
    ("local run:", 10),
)

MODE_CHOICES = (
    ("Head + lips", "motion_lip"),
    ("Lips only", "lip_only"),
    ("Head only", "motion"),
)
MODE_HELP = {
    "motion_lip": (
        "Ampixa talkinghead moves the head and mouth from your photo + speech. "
        "No driving video needed."
    ),
    "lip_only": "The portrait stays still. Only the mouth follows the audio.",
    "motion": (
        "Head and expression follow the driving clip via LivePortrait. "
        "Lip-sync is skipped (talkinghead weights are not required)."
    ),
}
GESTURE_UI_CHOICES = (
    ("Auto gestures", "auto"),
    ("No gestures", "none"),
)
EMOTION_UI_CHOICES = (("Default expression", "none"),) + tuple(
    (e.capitalize(), e) for e in EMOTION_CHOICES
)
REGION_LABELS = {
    "all": "Face (pose + expression)",
    "pose": "Pose only",
    "exp": "Expression only",
    "lip": "Mouth region (LivePortrait)",
    "eyes": "Eyes only",
}
DRIVING_OPTION_LABELS = {
    "expression-friendly": "Follow expression",
    "pose-friendly": "Follow head pose",
}
PROFILE_LABELS = {
    "quality": "Quality",
    "speed": "Faster",
    "turbo": "Turbo",
    "ultra": "Ultra",
    "reference": "Reference",
    "custom": "Custom",
}

# Tokens aligned with Apehealth (https://apehealth.vercel.app).
_FONT_HEAD = (
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2'
    "?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700"
    '&family=Fraunces:opsz,wght@9..144,400;9..144,600&display=swap">'
)
_APP_CSS = """
:root {
  --background: #f4efe4;
  --foreground: #1a1611;
  --card: #fffdf8;
  --chip: #efe6d6;
  --field: #fffdf8;
  --line: #d7ccba;
  --muted: #564c3f;
  --accent: #d89612;
  --accent-ink: #23180a;
  --ok: #246338;
  --over: #b14228;
  --ring: #b57a0c;
  color-scheme: light;
}
/* Gradio 6 puts the `dark` class on <body> when the OS asks for dark mode.
   Its dark palette paints text near-white on our cream background, so keep
   the light palette readable no matter which class the OS picks. */
:root.dark, :root .dark {
  --body-text-color: var(--foreground) !important;
  --body-background-fill: var(--background) !important;
  --background-fill-primary: var(--background) !important;
  --background-fill-secondary: var(--chip) !important;
  --border-color-primary: var(--line) !important;
  --border-color-accent: var(--line) !important;
  --block-label-text-color: var(--muted) !important;
  --block-title-text-color: var(--foreground) !important;
  --block-info-text-color: var(--muted) !important;
  --input-text-color: var(--foreground) !important;
  --table-text-color: var(--foreground) !important;
}
html, body, .gradio-container, .gradio-container.gradio-container {
  font-family: "DM Sans", ui-sans-serif, system-ui, sans-serif;
  background:
    radial-gradient(1100px 520px at 8% -12%, color-mix(in srgb, var(--accent) 16%, transparent), transparent 55%),
    var(--background) !important;
  color: var(--foreground) !important;
}
/* Force readable ink on prose, markdown, labels and buttons. */
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose span,
.gradio-container .prose strong,
.gradio-container .prose li,
.gradio-container .prose a {
  color: var(--foreground) !important;
}
.gradio-container .prose .muted,
.gradio-container .prose p.muted {
  color: var(--muted) !important;
}
.gradio-container .prose code {
  color: var(--foreground) !important;
}
.gradio-container .banner-ok,
.gradio-container .banner-ok strong,
.gradio-container .banner-ok span {
  color: var(--ok) !important;
}
.gradio-container .banner-warn,
.gradio-container .banner-warn strong,
.gradio-container .banner-warn span {
  color: var(--foreground) !important;
}
.gradio-container .error-summary,
.gradio-container .error-summary strong,
.gradio-container .error-summary span {
  color: var(--over) !important;
}
.gradio-container .tab-nav button,
.gradio-container button[role="tab"] {
  color: var(--foreground) !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  color: var(--accent-ink) !important;
}
.gradio-container .label-text,
.gradio-container .block-label,
.gradio-container .block-title,
.gradio-container .block-info,
.gradio-container label span {
  color: var(--muted) !important;
}
.gradio-container .reset-button {
  color: var(--muted) !important;
}
.gradio-container {
  max-width: 1180px !important;
  min-width: min(100%, 1180px) !important;
  width: 100% !important;
  margin: 0 auto;
  padding-top: 8px;
}
.app-header { margin: 8px 0 16px; }
.eyebrow {
  margin: 0 0 6px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  color: var(--muted);
}
.app-header h1 {
  font-family: Fraunces, "Times New Roman", serif;
  font-size: 2.1rem;
  font-weight: 400;
  letter-spacing: -0.02em;
  color: var(--foreground);
  margin: 0 0 8px;
  text-wrap: balance;
}
.hero-sub, .hero-sub p, .hero-sub span {
  color: var(--muted) !important;
  max-width: 62ch;
  line-height: 1.5;
  margin: 0;
}
.step-label, .step-label p, .step-label span, .step-label strong {
  font-family: "DM Sans", ui-sans-serif, sans-serif !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--muted) !important;
  margin: 16px 0 8px;
}
.banner-ok, .banner-warn, .error-summary {
  border-radius: 16px;
  padding: 14px 16px;
  line-height: 1.45;
}
.banner-ok {
  background: var(--chip);
  border: 1px solid var(--line);
  color: var(--ok);
}
.banner-warn {
  background: var(--chip);
  border: 1px solid var(--line);
  color: var(--foreground);
}
.error-summary {
  background: color-mix(in srgb, var(--over) 8%, var(--card));
  border: 1px solid color-mix(in srgb, var(--over) 40%, var(--line));
  color: var(--over);
}
button, .cta-btn button, .secondary button {
  min-height: 48px !important;
  border-radius: 9999px !important;
  font-weight: 600 !important;
  font-family: "DM Sans", ui-sans-serif, sans-serif !important;
}
button.primary, .cta-btn button, .gradio-container .primary {
  background: var(--accent) !important;
  color: var(--accent-ink) !important;
  border: 0 !important;
  box-shadow: none !important;
}
button.secondary, .gradio-container .secondary {
  background: var(--card) !important;
  color: var(--foreground) !important;
  border: 1px solid var(--line) !important;
}
.gradio-container .block {
  overflow: visible !important;
}
.gradio-container .block:has(.md),
.gradio-container .block:has(.html-container),
.gradio-container .block:has(.prose) {
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
  border-radius: 0 !important;
  padding: 4px 2px !important;
}
.gradio-container label,
.gradio-container .label-wrap span,
.gradio-container .block-label,
.gradio-container .block-title {
  color: var(--muted) !important;
  background: transparent !important;
  font-weight: 600 !important;
}
.gradio-container code {
  background: var(--chip) !important;
  color: var(--foreground) !important;
  border-radius: 8px;
  padding: 0.1em 0.4em;
}
.gradio-container .tab-nav,
.gradio-container [role="tablist"] {
  background: var(--chip) !important;
  border-radius: 9999px !important;
  padding: 4px !important;
  border: 0 !important;
  width: fit-content;
  gap: 4px;
}
.gradio-container .tab-nav button,
.gradio-container button[role="tab"] {
  border-radius: 9999px !important;
  min-height: 40px !important;
  color: var(--foreground) !important;
  background: transparent !important;
  border: 0 !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  background: var(--accent) !important;
  color: var(--accent-ink) !important;
}
.gradio-container input,
.gradio-container textarea,
.gradio-container .wrap {
  color: var(--foreground) !important;
}
.gradio-container input[type="text"],
.gradio-container textarea {
  background: var(--field) !important;
  border: 1px solid var(--line) !important;
  border-radius: 16px !important;
}
.gradio-container fieldset label,
.gradio-container .form > .wrap:has(input[type="radio"]) label {
  background: var(--chip) !important;
  color: var(--foreground) !important;
  border-radius: 9999px !important;
}
:focus-visible {
  outline: 2px solid var(--ring) !important;
  outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after {
    animation-duration: 0.01ms !important;
    transition-duration: 0.01ms !important;
  }
}
"""


def _as_path(value) -> Path | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return Path(value)
    name = getattr(value, "name", None)
    return Path(name) if name else None


def _guess_pct(message: str, current: int) -> int:
    lower = message.lower()
    for needle, pct in _STAGE_HINTS:
        if needle.lower() in lower:
            return max(current, pct)
    return current


def _resolve_choice(value: str | None, pairs: tuple[tuple[str, str], ...], default: str) -> str:
    if not value:
        return default
    for label, code in pairs:
        if value in (label, code):
            return code
    return value


def normalize_mode(value: str | None) -> str:
    return _resolve_choice(value, MODE_CHOICES, "motion_lip")


def normalize_gestures(value: str | None) -> str:
    return _resolve_choice(value, GESTURE_UI_CHOICES, "auto")


def normalize_emotion(value: str | None) -> str | None:
    code = _resolve_choice(value, EMOTION_UI_CHOICES, "none")
    if code in ("none", "", None):
        return None
    return code


def normalize_region(value: str | None) -> str:
    return _resolve_choice(value, tuple(_choice_pairs_region()), "all")


def normalize_driving_option(value: str | None) -> str:
    return _resolve_choice(value, tuple(_choice_pairs_driving_option()), "expression-friendly")


def normalize_profile(value: str | None) -> str:
    return _resolve_choice(value, tuple(_choice_pairs_profile()), "quality")


def labeled_choices(codes: tuple[str, ...], labels: dict[str, str]) -> list[tuple[str, str]]:
    return [(labels.get(code, code), code) for code in codes]


def media_requirements(mode: str) -> dict[str, str]:
    """Return required/recommended/optional/hidden for source, audio, driving."""
    code = normalize_mode(mode)
    if code == "lip_only":
        return {"source": "required", "audio": "required", "driving": "hidden"}
    if code == "motion":
        return {"source": "required", "audio": "optional", "driving": "recommended"}
    # motion_lip: talkinghead owns head+lips from photo+audio
    return {"source": "required", "audio": "required", "driving": "hidden"}


def _has_upload(value) -> bool:
    return _as_path(value) is not None


def missing_media_messages(mode, source, audio, driving) -> list[str]:
    """User-facing missing-input lines for the create form (no pipeline run)."""
    req = media_requirements(mode)
    code = normalize_mode(mode)
    messages: list[str] = []
    if req["source"] == "required" and not _has_upload(source):
        messages.append("Add a portrait image or short video.")
    if req["audio"] == "required" and not _has_upload(audio):
        messages.append("Add speech audio (WAV or MP3).")
    if code == "motion" and not _has_upload(driving) and not _has_upload(audio):
        messages.append("Add a driving video, or audio so JoyVASA can invent motion.")
    return messages


def field_label(base: str, kind: str) -> str:
    if kind == "required":
        return f"{base} (required)"
    if kind == "recommended":
        return f"{base} (recommended)"
    if kind == "optional":
        return f"{base} (optional)"
    return base


def mode_help_text(mode: str) -> str:
    return MODE_HELP.get(normalize_mode(mode), MODE_HELP["motion_lip"])


def weights_needed(mode: str, info: dict) -> list[str]:
    code = normalize_mode(mode)
    missing: list[str] = []
    if code == "motion" and not info.get("motion"):
        missing.append("head-motion models")
    if code in {"motion_lip", "lip_only"} and not info.get("talkinghead"):
        missing.append("talkinghead models")
    return missing


def banner_markdown(mode: str, info: dict) -> str:
    missing = weights_needed(mode, info)
    if not missing:
        return (
            '<div class="banner-ok"><strong>Models are on this Mac.</strong> '
            "Generate stays offline.</div>"
        )
    joined = " and ".join(missing)
    return (
        f'<div class="banner-warn"><strong>Download {joined} first.</strong> '
        "Open the Weights tab, then come back here.</div>"
    )


def error_summary_markdown(messages: list[str]) -> str:
    if not messages:
        return ""
    items = "".join(f"<li>{html.escape(msg)}</li>" for msg in messages)
    return (
        '<div class="error-summary" role="alert" tabindex="-1">'
        "<strong>There is a problem</strong>"
        f"<ul>{items}</ul></div>"
    )


def _choice_pairs_region() -> list[tuple[str, str]]:
    return labeled_choices(ANIMATION_REGIONS, REGION_LABELS)


def _choice_pairs_driving_option() -> list[tuple[str, str]]:
    return labeled_choices(DRIVING_OPTIONS, DRIVING_OPTION_LABELS)


def _choice_pairs_profile() -> list[tuple[str, str]]:
    return labeled_choices(MLX_PROFILE_CHOICES, PROFILE_LABELS)


class _QueueLogHandler(logging.Handler):
    def __init__(self, events: queue.Queue):
        super().__init__(level=logging.INFO)
        self.events = events
        self.setFormatter(logging.Formatter("%(levelname)s [%(name)s] %(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.events.put(("log", self.format(record)))
        except Exception:
            pass


def run_pipeline(
    source,
    audio,
    driving,
    mode: str,
    output: str,
    head_motion: float | None,
    gestures: str | None,
    emotion: str | None,
    checkpoint_dir: str,
    *,
    animation_region: str | None = None,
    driving_option: str | None = None,
    relative_motion: bool | None = None,
    stitching: bool | None = None,
    profile: str | None = None,
    fps: int | None = None,
    max_seconds: int | None = None,
):
    folder = (checkpoint_dir or "").strip()
    mode = normalize_mode(mode)
    gestures_code = normalize_gestures(gestures) if gestures is not None else None
    emotion_code = normalize_emotion(emotion) if emotion is not None else None
    if animation_region is not None:
        animation_region = normalize_region(animation_region)
    if driving_option is not None:
        driving_option = normalize_driving_option(driving_option)
    if profile is not None:
        profile = normalize_profile(profile)
    if folder:
        apply_checkpoint_dir(folder)
        save_settings(
            checkpoint_dir=str(Path(folder).expanduser()),
            animation_region=animation_region,
            driving_option=driving_option,
            profile=profile,
        )
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        driving=driving,
        output=output or "results/output.mp4",
        mode=mode,
        head_motion=head_motion,
        gestures=gestures_code,
        emotion=emotion_code if emotion_code is not None else emotion,
        checkpoint_dir=folder or None,
        animation_region=animation_region,
        driving_option=driving_option,
        relative_motion=relative_motion,
        stitching=stitching,
        profile=profile,
        fps=fps,
        max_seconds=max_seconds,
    )
    cfg.validate_inputs()
    ensure_ffmpeg()
    TalkingPortraitPipeline(cfg).run()
    return str(cfg.output)


def iter_download_progress(folder: str, motion: bool, talkinghead: bool):
    dest = (folder or "").strip() or str(default_checkpoint_dir())
    events: queue.Queue = queue.Queue()

    def progress(frac: float, message: str) -> None:
        events.put(("p", float(frac), str(message)))

    def worker() -> None:
        try:
            info = prefetch_to_dir(
                dest,
                motion=bool(motion),
                talkinghead=bool(talkinghead),
                progress=progress,
            )
            events.put(("ok", 1.0, format_status(info)))
        except Exception as exc:  # noqa: BLE001
            log.exception("weight download failed")
            events.put(("err", 0.0, str(exc)))

    threading.Thread(target=worker, daemon=True).start()
    last_pct, last_msg = 0, "Starting download (multi-GB; stays on this Mac)…"
    yield last_pct, last_msg
    while True:
        try:
            kind, frac, msg = events.get(timeout=0.2)
        except queue.Empty:
            yield last_pct, last_msg
            continue
        if kind == "p":
            last_pct = int(round(max(0.0, min(1.0, frac)) * 100))
            last_msg = msg
            yield last_pct, last_msg
            continue
        if kind == "ok":
            yield 100, msg
            return
        yield last_pct, f"Download failed: {msg}"
        return


def iter_generate(
    source,
    audio,
    driving,
    mode: str,
    output: str,
    head_motion: float | None,
    gestures: str | None,
    emotion: str | None,
    checkpoint_dir: str,
    animation_region: str,
    driving_option: str,
    relative_motion: bool,
    stitching: bool,
    profile: str,
    fps: float | int,
    max_seconds: float | int,
):
    """Yield (video, percent, log_text, status) while the local pipeline runs."""
    events: queue.Queue = queue.Queue()
    handler = _QueueLogHandler(events)
    root = logging.getLogger()
    prev_level = root.level
    if root.level > logging.INFO or root.level == logging.NOTSET:
        root.setLevel(logging.INFO)
    root.addHandler(handler)
    pkg = logging.getLogger("talkingportrait_mlx")
    pkg.addHandler(handler)
    lines: list[str] = []
    mode = normalize_mode(mode)
    gestures_code = normalize_gestures(gestures) if gestures is not None else None
    emotion_code = normalize_emotion(emotion) if emotion is not None else None
    animation_region = normalize_region(animation_region)
    driving_option = normalize_driving_option(driving_option)
    profile = normalize_profile(profile)

    def worker() -> None:
        try:
            path = run_pipeline(
                _as_path(source),
                _as_path(audio),
                _as_path(driving),
                mode,
                output,
                head_motion,
                gestures_code,
                emotion_code,
                checkpoint_dir,
                animation_region=animation_region,
                driving_option=driving_option,
                relative_motion=bool(relative_motion),
                stitching=bool(stitching),
                profile=profile,
                fps=int(fps) if fps else None,
                max_seconds=int(max_seconds) if max_seconds else None,
            )
            events.put(("ok", path))
        except (PipelineNotReadyError, TalkingPortraitError, FileNotFoundError, ValueError) as exc:
            events.put(("err", str(exc)))
        except Exception as exc:  # noqa: BLE001
            log.exception("generate failed")
            events.put(("err", str(exc)))

    threading.Thread(target=worker, daemon=True).start()
    pct = 5
    status = "Running locally (this can take several minutes)…"
    lines.append(status)
    yield None, pct, "\n".join(lines), status
    while True:
        try:
            item = events.get(timeout=0.25)
        except queue.Empty:
            yield None, pct, "\n".join(lines[-80:]), status
            continue
        kind = item[0]
        if kind == "log":
            lines.append(item[1])
            pct = _guess_pct(item[1], pct)
            status = item[1]
            yield None, pct, "\n".join(lines[-80:]), status
            continue
        pkg.removeHandler(handler)
        root.removeHandler(handler)
        root.setLevel(prev_level)
        if kind == "ok":
            lines.append("done")
            yield item[1], 100, "\n".join(lines[-80:]), "done"
            return
        err = f"Failed: {item[1]}"
        lines.append(err)
        yield None, pct, "\n".join(lines[-80:]), err
        return


def _theme():
    import gradio as gr

    amber = gr.themes.Color(
        c50="#fbf6ea",
        c100="#efe6d6",
        c200="#e8d4a8",
        c300="#e0bc6a",
        c400="#d89612",
        c500="#d89612",
        c600="#b57a0c",
        c700="#8a5d0a",
        c800="#5c3e08",
        c900="#23180a",
        c950="#1a1611",
        name="ape_amber",
    )
    theme = gr.themes.Soft(
        primary_hue=amber,
        secondary_hue="stone",
        neutral_hue="stone",
        font=gr.themes.GoogleFont("DM Sans"),
        font_mono=gr.themes.GoogleFont("DM Sans"),
    )
    extras = {
        "body_background_fill": "#f4efe4",
        "body_text_color": "#1a1611",
        "background_fill_primary": "#f4efe4",
        "background_fill_secondary": "#efe6d6",
        "block_background_fill": "#fffdf8",
        "block_label_background_fill": "#efe6d6",
        "block_label_text_color": "#564c3f",
        "block_title_text_color": "#1a1611",
        "block_info_text_color": "#564c3f",
        "border_color_primary": "#d7ccba",
        "button_primary_background_fill": "#d89612",
        "button_primary_text_color": "#23180a",
        "button_secondary_background_fill": "#fffdf8",
        "button_secondary_text_color": "#1a1611",
        "input_background_fill": "#fffdf8",
        "checkbox_background_color": "#fffdf8",
        "checkbox_label_background_fill": "#efe6d6",
        "checkbox_label_text_color": "#1a1611",
        "checkbox_label_background_fill_selected": "#d89612",
        "checkbox_label_text_color_selected": "#23180a",
        "button_large_radius": "9999px",
        "button_small_radius": "9999px",
        "block_radius": "24px",
    }
    dark = {f"{key}_dark": value for key, value in extras.items()}
    try:
        return theme.set(**extras, **dark)
    except TypeError:
        try:
            return theme.set(**extras)
        except TypeError:
            return theme


def _gradio_major() -> int:
    import gradio as gr

    return int(str(gr.__version__).split(".")[0])


_FORCE_LIGHT_JS = """
() => {
  const root = document.documentElement;
  const lock = () => {
    root.classList.remove("dark");
    root.style.colorScheme = "light";
    const body = document.body;
    if (body) {
      // Gradio 6 toggles `dark` on <body>, not <html>.
      body.classList.remove("dark");
      body.style.colorScheme = "light";
    }
  };
  lock();
  const observer = new MutationObserver(lock);
  observer.observe(root, { attributes: true, attributeFilter: ["class"] });
  if (document.body) {
    observer.observe(document.body, { attributes: true, attributeFilter: ["class"] });
  } else {
    document.addEventListener("DOMContentLoaded", () => {
      lock();
      observer.observe(document.body, { attributes: true, attributeFilter: ["class"] });
    });
  }
}
"""


def _style_kwargs() -> dict:
    return {"theme": _theme(), "css": _APP_CSS, "head": _FONT_HEAD, "js": _FORCE_LIGHT_JS}


def build_app():
    import gradio as gr

    cfg = load_config()
    settings = load_settings()
    start_dir = (
        (cfg.ui.checkpoint_dir or "").strip()
        or settings.get("checkpoint_dir")
        or str(default_checkpoint_dir())
    )
    apply_checkpoint_dir(start_dir)
    start_info = inspect_checkpoint_dir(start_dir)
    weights_missing = not start_info.get("talkinghead")
    req0 = media_requirements("motion_lip")

    blocks_kwargs = {"title": "TalkingPortraitMLX"}
    if _gradio_major() >= 4:
        blocks_kwargs["fill_width"] = True
    if _gradio_major() < 6:
        blocks_kwargs.update(_style_kwargs())
    with gr.Blocks(**blocks_kwargs) as demo:
        info_state = gr.State(start_info)
        gr.HTML(
            '<div class="app-header">'
            '<p class="eyebrow">Local · stays on this Mac</p>'
            "<h1>TalkingPortraitMLX</h1>"
            '<p class="hero-sub">Add a face, speech, and (for head motion) a driving clip. '
            "Nothing is uploaded to a server.</p>"
            "</div>"
        )
        banner = gr.HTML(banner_markdown("motion_lip", start_info))

        with gr.Tabs(selected="weights" if weights_missing else "create"):
            with gr.Tab("Create", id="create"):
                with gr.Row():
                    with gr.Column(scale=5):
                        form_errors = gr.HTML("", visible=False)
                        gr.Markdown("1 · Choose what moves", elem_classes=["step-label"])
                        mode = gr.Radio(
                            choices=list(MODE_CHOICES),
                            value="motion_lip",
                            label="Mode",
                            info="There is no text prompt. Motion comes from the files you add.",
                        )
                        mode_help = gr.Markdown(mode_help_text("motion_lip"))
                        gr.Markdown("2 · Add media", elem_classes=["step-label"])
                        source = gr.File(
                            label=field_label("Portrait image or video", req0["source"]),
                            file_types=[".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".webm"],
                        )
                        audio = gr.File(
                            label=field_label("Speech audio", req0["audio"]),
                            file_types=[".wav", ".mp3", ".m4a", ".aac", ".flac"],
                        )
                        driving = gr.File(
                            label=field_label("Driving video", req0["driving"]),
                            file_types=[".mp4", ".mov", ".mkv", ".webm"],
                        )
                        with gr.Accordion("Motion options", open=False):
                            gr.Markdown(
                                "Used when a driving video is present. "
                                "These match the CLI animation-region and driving-option flags."
                            )
                            animation_region = gr.Radio(
                                choices=_choice_pairs_region(),
                                value=settings.get("animation_region") or "all",
                                label="What to copy from the driving clip",
                            )
                            driving_option = gr.Radio(
                                choices=_choice_pairs_driving_option(),
                                value=settings.get("driving_option") or "expression-friendly",
                                label="How strongly to follow the driver",
                            )
                            with gr.Row():
                                relative_motion = gr.Checkbox(value=True, label="Relative motion")
                                stitching = gr.Checkbox(value=True, label="Stitch face onto shoulders")
                            profile = gr.Radio(
                                choices=_choice_pairs_profile(),
                                value=settings.get("profile") or "quality",
                                label="LivePortrait speed vs quality",
                            )
                        with gr.Accordion("Talkinghead and output", open=False):
                            head_motion = gr.Slider(
                                minimum=0.0,
                                maximum=1.5,
                                value=float(cfg.talkinghead.head_motion),
                                step=0.1,
                                label="Head motion strength",
                                info="Used for Head + lips. Lips only forces 0.",
                            )
                            gestures = gr.Radio(
                                choices=list(GESTURE_UI_CHOICES),
                                value=cfg.talkinghead.gestures or "auto",
                                label="Gestures",
                            )
                            emotion = gr.Radio(
                                choices=list(EMOTION_UI_CHOICES),
                                value="none",
                                label="Emotion",
                            )
                            with gr.Row():
                                fps = gr.Number(value=cfg.runtime.fps, label="Output frames per second", precision=0)
                                max_seconds = gr.Number(
                                    value=cfg.runtime.max_seconds,
                                    label="Max length (seconds)",
                                    precision=0,
                                )
                            output = gr.Textbox(value="results/output.mp4", label="Save video as")
                        gr.Markdown("3 · Generate on this Mac", elem_classes=["step-label"])
                        run = gr.Button("Generate", variant="primary", elem_classes=["cta-btn"])
                    with gr.Column(scale=5):
                        video = gr.Video(label="Result")
                        gen_bar = gr.Slider(
                            minimum=0,
                            maximum=100,
                            value=0,
                            step=1,
                            label="Generate progress",
                            interactive=False,
                        )
                        status = gr.Textbox(label="Status", interactive=False)
                        with gr.Accordion("Log", open=False):
                            logs = gr.Textbox(label="Log", lines=10, interactive=False)

            with gr.Tab("Weights", id="weights"):
                gr.Markdown(
                    "Download models once to a folder you control (~284 MB talkinghead Core ML + ONNX). "
                    "Generate never fetches from the internet. "
                    "The path is saved in `~/.talkingportrait_mlx/settings.json`."
                )
                checkpoint = gr.Textbox(
                    value=start_dir,
                    label="Local checkpoint folder",
                    info="talkinghead/ and optional liveportrait_mlx/ are written here.",
                )
                with gr.Row():
                    dl_motion = gr.Checkbox(
                        value=bool(settings.get("download_motion", True)),
                        label="Head-only models (LivePortrait)",
                    )
                    dl_lips = gr.Checkbox(
                        value=bool(settings.get("download_talkinghead", True)),
                        label="talkinghead models (Ampixa Core ML)",
                    )
                with gr.Row():
                    download_btn = gr.Button(
                        "Download to this folder",
                        variant="primary" if weights_missing else "secondary",
                        elem_classes=["cta-btn"] if weights_missing else ["secondary"],
                    )
                    use_btn = gr.Button("Use this folder", variant="secondary")
                dl_bar = gr.Slider(
                    minimum=0,
                    maximum=100,
                    value=0,
                    step=1,
                    label="Download progress",
                    interactive=False,
                )
                weight_status = gr.Textbox(
                    value=format_status(start_info),
                    label="Files on disk",
                    lines=4,
                    interactive=False,
                )

        def _on_mode(selected, info):
            code = normalize_mode(selected)
            req = media_requirements(code)
            driving_kind = req["driving"]
            driving_label = (
                "Driving video (not used in this mode)"
                if driving_kind == "hidden"
                else field_label("Driving video", driving_kind)
            )
            return (
                mode_help_text(code),
                banner_markdown(code, info or {}),
                gr.update(label=field_label("Portrait image or video", req["source"])),
                gr.update(label=field_label("Speech audio", req["audio"])),
                gr.update(label=driving_label),
            )

        def _on_use(folder, selected_mode):
            dest = (folder or "").strip() or str(default_checkpoint_dir())
            apply_checkpoint_dir(dest)
            save_settings(checkpoint_dir=dest)
            info = inspect_checkpoint_dir(dest)
            status_text = "Using this folder.\n" + format_status(info)
            return dest, status_text, info, banner_markdown(selected_mode, info)

        def _iter_download(folder, motion, lips, selected_mode):
            last_info = inspect_checkpoint_dir(folder)
            for pct, msg in iter_download_progress(folder, motion, lips):
                failed = str(msg).startswith("Download failed")
                if pct >= 100 and not failed:
                    last_info = inspect_checkpoint_dir(folder)
                busy = pct < 100 and not failed
                yield (
                    pct,
                    msg,
                    last_info,
                    banner_markdown(selected_mode, last_info),
                    gr.update(interactive=not busy),
                )

        def _iter_generate_ui(
            source_f,
            audio_f,
            driving_f,
            selected_mode,
            output_path,
            head_m,
            gest,
            emo,
            checkpoint_dir,
            region,
            drive_opt,
            rel_motion,
            stitch,
            prof,
            fps_v,
            max_s,
            info,
        ):
            problems = missing_media_messages(selected_mode, source_f, audio_f, driving_f)
            problems.extend(
                f"Download {name} in the Weights tab."
                for name in weights_needed(selected_mode, info or {})
            )
            if problems:
                summary = error_summary_markdown(problems)
                yield (
                    None,
                    0,
                    "",
                    "There is a problem — see the list on the left.",
                    gr.update(value=summary, visible=True),
                    gr.update(interactive=True),
                )
                return
            for video_path, pct, log_text, st in iter_generate(
                source_f,
                audio_f,
                driving_f,
                selected_mode,
                output_path,
                head_m,
                gest,
                emo,
                checkpoint_dir,
                region,
                drive_opt,
                rel_motion,
                stitch,
                prof,
                fps_v,
                max_s,
            ):
                busy = st != "done" and not str(st).startswith("Failed")
                err_html = (
                    error_summary_markdown([str(st)[8:].lstrip()])
                    if str(st).startswith("Failed:")
                    else ""
                )
                yield (
                    video_path,
                    pct,
                    log_text,
                    st,
                    gr.update(value=err_html, visible=bool(err_html)),
                    gr.update(interactive=not busy),
                )

        mode.change(
            _on_mode,
            inputs=[mode, info_state],
            outputs=[mode_help, banner, source, audio, driving],
        )
        download_btn.click(
            _iter_download,
            inputs=[checkpoint, dl_motion, dl_lips, mode],
            outputs=[dl_bar, weight_status, info_state, banner, download_btn],
            show_progress="full",
        )
        use_btn.click(
            _on_use,
            inputs=[checkpoint, mode],
            outputs=[checkpoint, weight_status, info_state, banner],
        )
        checkpoint.submit(
            _on_use,
            inputs=[checkpoint, mode],
            outputs=[checkpoint, weight_status, info_state, banner],
        )
        run.click(
            _iter_generate_ui,
            inputs=[
                source,
                audio,
                driving,
                mode,
                output,
                head_motion,
                gestures,
                emotion,
                checkpoint,
                animation_region,
                driving_option,
                relative_motion,
                stitching,
                profile,
                fps,
                max_seconds,
                info_state,
            ],
            outputs=[video, gen_bar, logs, status, form_errors, run],
            show_progress="full",
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TalkingPortraitMLX localhost UI")
    parser.add_argument("--host", default=None, help="bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args(argv)
    setup_logging(logging.INFO)
    cfg = load_config()
    host = args.host or cfg.ui.host
    port = args.port or cfg.ui.port
    if host not in {"127.0.0.1", "localhost"}:
        log.warning("UI should bind localhost for a private local app; got host=%s", host)
    ensure_ffmpeg()
    demo = build_app()
    log.info("starting local UI at http://%s:%s (share disabled)", host, port)
    launch_kwargs = {
        "server_name": host,
        "server_port": port,
        "share": False,
        "inbrowser": False,
    }
    if _gradio_major() >= 6:
        launch_kwargs.update(_style_kwargs())
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
