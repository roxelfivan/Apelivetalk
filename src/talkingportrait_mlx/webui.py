"""Localhost Gradio UI. Binds 127.0.0.1 only; share links are disabled."""

from __future__ import annotations

import argparse
import html
import logging
import queue
import sys
import threading
from pathlib import Path

from talkingportrait_mlx.config import (
    ANIMATION_REGIONS,
    DRIVING_OPTIONS,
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
    ("loading MuseTalk", 65),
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
        "Driving video moves the head. Speech audio moves the mouth. "
        "This is the usual setup."
    ),
    "lip_only": "The portrait stays still. Only the mouth follows the audio.",
    "motion": (
        "Head and expression follow the driving clip. Lip-sync is skipped "
        "(faster; MuseTalk weights are not required)."
    ),
}
QUANT_CHOICES = (
    ("Full quality (fp16)", "fp16"),
    ("Smaller RAM (q8)", "q8"),
    ("Smallest RAM (q4)", "q4"),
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

# Design tokens from UI/UX Pro Max (minimal dark tool palette).
_APP_CSS = """
:root {
  --color-primary: #EC4899;
  --color-accent: #2563EB;
  --color-on-accent: #FFFFFF;
  --color-background: #0F172A;
  --color-foreground: #F8FAFC;
  --color-card: #192134;
  --color-muted: #201A32;
  --color-muted-foreground: #94A3B8;
  --color-border: rgba(255,255,255,0.12);
  --color-destructive: #DC2626;
  --color-ring: #EC4899;
  color-scheme: dark;
}
html, body, .gradio-container, .gradio-container.gradio-container {
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  background: var(--color-background) !important;
  color: var(--color-foreground) !important;
  color-scheme: dark;
}
.gradio-container {
  max-width: 1180px !important;
  min-width: min(100%, 1180px) !important;
  width: 100% !important;
  margin: 0 auto;
}
.hero-title, .hero-title h1, .hero-title p, .hero-title span {
  color: var(--color-foreground) !important;
  font-size: 1.75rem;
  font-weight: 650;
  letter-spacing: -0.02em;
  max-inline-size: 28ch;
  text-wrap: balance;
  margin-bottom: 4px;
}
.hero-sub, .hero-sub p, .hero-sub span {
  color: var(--color-muted-foreground) !important;
  max-width: 62ch;
  line-height: 1.5;
}
.step-label, .step-label p, .step-label span {
  color: var(--color-foreground) !important;
  font-weight: 600;
  margin: 8px 0 4px;
}
.banner-ok, .banner-warn, .error-summary {
  border-radius: 10px;
  padding: 12px 14px;
  line-height: 1.45;
  color: var(--color-foreground);
}
.banner-ok { background: #132337; border: 1px solid rgba(37,99,235,0.45); }
.banner-warn { background: #2A1B28; border: 1px solid rgba(236,72,153,0.45); }
.error-summary {
  background: #3F1212;
  border: 1px solid var(--color-destructive);
  color: #FEE2E2;
}
button.primary, .cta-btn button {
  min-height: 44px;
  background: var(--color-accent) !important;
  color: var(--color-on-accent) !important;
}
button.secondary { min-height: 44px; }
.gradio-container label,
.gradio-container .label-wrap span,
.gradio-container .block-label,
.gradio-container .block-title {
  color: #93C5FD !important;
}
.gradio-container code {
  background: #1E293B !important;
  color: #F8FAFC !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container button[role="tab"][aria-selected="true"] {
  color: #93C5FD !important;
}
.gradio-container .svelte-1hfxr5g,
.gradio-container input[type="radio"] + span,
.gradio-container .wrap label {
  color: #F8FAFC !important;
}
:focus-visible {
  outline: 2px solid var(--color-ring) !important;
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


def normalize_quant(value: str | None) -> str:
    return _resolve_choice(value, QUANT_CHOICES, "fp16")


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
    return {"source": "required", "audio": "required", "driving": "recommended"}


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
    if code in {"motion_lip", "motion"} and not info.get("motion"):
        missing.append("head-motion models")
    if code in {"motion_lip", "lip_only"} and not info.get("musetalk"):
        missing.append("lip-sync models")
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
    quant: str,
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
    quant = normalize_quant(quant)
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
            quant=quant,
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
        musetalk_quant=quant,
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


def iter_download_progress(folder: str, motion: bool, musetalk: bool, quant: str):
    dest = (folder or "").strip() or str(default_checkpoint_dir())
    events: queue.Queue = queue.Queue()

    def progress(frac: float, message: str) -> None:
        events.put(("p", float(frac), str(message)))

    def worker() -> None:
        try:
            info = prefetch_to_dir(
                dest,
                motion=bool(motion),
                musetalk=bool(musetalk),
                quant=normalize_quant(quant) or "fp16",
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
    quant: str,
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
    quant = normalize_quant(quant)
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
                quant,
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

    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="pink",
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
    )
    extras = {
        "body_background_fill": "#0F172A",
        "body_text_color": "#F8FAFC",
        "background_fill_primary": "#0F172A",
        "background_fill_secondary": "#192134",
        "block_background_fill": "#192134",
        "block_label_background_fill": "#1E293B",
        "block_label_text_color": "#93C5FD",
        "block_title_text_color": "#F8FAFC",
        "block_info_text_color": "#94A3B8",
        "border_color_primary": "#334155",
        "button_primary_background_fill": "#2563EB",
        "button_primary_text_color": "#FFFFFF",
        "button_secondary_background_fill": "#334155",
        "button_secondary_text_color": "#F8FAFC",
        "input_background_fill": "#1E293B",
        "checkbox_background_color": "#1E293B",
        "checkbox_label_background_fill": "#1E293B",
        "checkbox_label_text_color": "#F8FAFC",
        "checkbox_label_background_fill_selected": "#2563EB",
        "checkbox_label_text_color_selected": "#FFFFFF",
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


def _style_kwargs() -> dict:
    return {"theme": _theme(), "css": _APP_CSS}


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
    weights_missing = not (start_info.get("motion") and start_info.get("musetalk"))
    req0 = media_requirements("motion_lip")

    blocks_kwargs = {"title": "TalkingPortraitMLX"}
    if _gradio_major() >= 4:
        blocks_kwargs["fill_width"] = True
    if _gradio_major() < 6:
        blocks_kwargs.update(_style_kwargs())
    with gr.Blocks(**blocks_kwargs) as demo:
        info_state = gr.State(start_info)
        gr.Markdown("# TalkingPortraitMLX", elem_classes=["hero-title"])
        gr.Markdown(
            "Local talking portrait on this Mac. Nothing is uploaded to a server. "
            "Add a face, speech, and (for head motion) a driving clip, then generate.",
            elem_classes=["hero-sub"],
        )
        banner = gr.HTML(banner_markdown("motion_lip", start_info))

        with gr.Tabs(selected="weights" if weights_missing else "create"):
            with gr.Tab("Create", id="create"):
                with gr.Row():
                    with gr.Column(scale=5):
                        form_errors = gr.HTML("")
                        gr.Markdown("**1. Choose what moves**", elem_classes=["step-label"])
                        mode = gr.Radio(
                            choices=list(MODE_CHOICES),
                            value="motion_lip",
                            label="Mode",
                            info="There is no text prompt. Motion comes from the files you add.",
                        )
                        mode_help = gr.Markdown(mode_help_text("motion_lip"))
                        gr.Markdown("**2. Add media**", elem_classes=["step-label"])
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
                        with gr.Accordion("Quality and output", open=False):
                            quant = gr.Radio(
                                choices=list(QUANT_CHOICES),
                                value=settings.get("quant") or "fp16",
                                label="Lip-sync quality",
                                info="q8 or q4 if this Mac is short on unified memory.",
                            )
                            with gr.Row():
                                fps = gr.Number(value=cfg.runtime.fps, label="Output frames per second", precision=0)
                                max_seconds = gr.Number(
                                    value=cfg.runtime.max_seconds,
                                    label="Max length (seconds)",
                                    precision=0,
                                )
                            output = gr.Textbox(value="results/output.mp4", label="Save video as")
                        gr.Markdown("**3. Generate on this Mac**", elem_classes=["step-label"])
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
                    "Download multi-GB MLX snapshots once to a folder you control. "
                    "Generate never fetches from the internet. "
                    "MuseTalk precision follows **Lip-sync quality** on the Create tab. "
                    "The path is saved in `~/.talkingportrait_mlx/settings.json`."
                )
                checkpoint = gr.Textbox(
                    value=start_dir,
                    label="Local checkpoint folder",
                    info="liveportrait_mlx/ and musetalk/ are written here. Existing files are reused.",
                )
                with gr.Row():
                    dl_motion = gr.Checkbox(
                        value=bool(settings.get("download_motion", True)),
                        label="Head-motion models (LivePortrait)",
                    )
                    dl_lips = gr.Checkbox(
                        value=bool(settings.get("download_musetalk", True)),
                        label="Lip-sync models (MuseTalk)",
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
                "Driving video (not used in lips-only)"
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

        def _on_use(folder, q, selected_mode):
            dest = (folder or "").strip() or str(default_checkpoint_dir())
            apply_checkpoint_dir(dest)
            save_settings(checkpoint_dir=dest, quant=normalize_quant(q))
            info = inspect_checkpoint_dir(dest)
            status_text = "Using this folder.\n" + format_status(info)
            return dest, status_text, info, banner_markdown(selected_mode, info)

        def _iter_download(folder, motion, lips, q, selected_mode):
            last_info = inspect_checkpoint_dir(folder)
            for pct, msg in iter_download_progress(folder, motion, lips, q):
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
            q,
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
                yield None, 0, "", "There is a problem — see the list on the left.", summary, gr.update(interactive=True)
                return
            for video_path, pct, log_text, st in iter_generate(
                source_f,
                audio_f,
                driving_f,
                selected_mode,
                output_path,
                q,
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
                yield video_path, pct, log_text, st, err_html, gr.update(interactive=not busy)

        mode.change(
            _on_mode,
            inputs=[mode, info_state],
            outputs=[mode_help, banner, source, audio, driving],
        )
        download_btn.click(
            _iter_download,
            inputs=[checkpoint, dl_motion, dl_lips, quant, mode],
            outputs=[dl_bar, weight_status, info_state, banner, download_btn],
            show_progress="full",
        )
        use_btn.click(
            _on_use,
            inputs=[checkpoint, quant, mode],
            outputs=[checkpoint, weight_status, info_state, banner],
        )
        checkpoint.submit(
            _on_use,
            inputs=[checkpoint, quant, mode],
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
                quant,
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
