"""Localhost Gradio UI. Binds 127.0.0.1 only; share links are disabled."""

from __future__ import annotations

import argparse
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
                quant=quant or "fp16",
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

    with gr.Blocks(title="TalkingPortraitMLX") as demo:
        gr.Markdown(
            "# TalkingPortraitMLX\n"
            "Local Apple Silicon talking portrait (MLX). "
            "This UI never leaves your machine. "
            f"Open **http://{cfg.ui.host}:{cfg.ui.port}** only on this computer.\n\n"
            "Default **motion_lip**: driving video controls head motion; audio controls the mouth. "
            "Weights download only when you click Download."
        )
        with gr.Accordion("Weights (local drive)", open=weights_missing):
            gr.Markdown(
                "Prefetch multi-GB MLX snapshots to a folder you control, then generate offline. "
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
                    label="Download LivePortrait motion",
                )
                dl_lips = gr.Checkbox(
                    value=bool(settings.get("download_musetalk", True)),
                    label="Download MuseTalk lips",
                )
            with gr.Row():
                download_btn = gr.Button("Download to this folder", variant="primary")
                use_btn = gr.Button("Use this folder")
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
                label="Local files",
                lines=4,
                interactive=False,
            )

        with gr.Row():
            source = gr.File(label="Source image or video", file_types=["image", "video"])
            audio = gr.File(label="Audio (WAV/MP3)", file_types=["audio"])
            driving = gr.File(label="Driving video (optional)", file_types=["video"])
        mode = gr.Radio(
            choices=["motion_lip", "lip_only", "motion"],
            value="motion_lip",
            label="Mode",
            info="motion_lip = head then lips. lip_only = still face. motion = LivePortrait only.",
        )
        with gr.Accordion("Motion (from driving video)", open=False):
            gr.Markdown(
                "There is no text prompt. The **driving video** is the motion. "
                "These knobs match the CLI `--animation-region` / `--driving-option`."
            )
            animation_region = gr.Radio(
                choices=list(ANIMATION_REGIONS),
                value=settings.get("animation_region") or "all",
                label="Animation region",
            )
            driving_option = gr.Radio(
                choices=list(DRIVING_OPTIONS),
                value=settings.get("driving_option") or "expression-friendly",
                label="Driving option",
            )
            with gr.Row():
                relative_motion = gr.Checkbox(value=True, label="Relative motion")
                stitching = gr.Checkbox(value=True, label="Stitching")
            profile = gr.Radio(
                choices=list(MLX_PROFILE_CHOICES),
                value=settings.get("profile") or "quality",
                label="LivePortrait MLX profile",
            )
        with gr.Row():
            quant = gr.Radio(
                choices=["fp16", "q8", "q4"],
                value=settings.get("quant") or "fp16",
                label="MuseTalk quantization",
            )
            fps = gr.Number(value=cfg.runtime.fps, label="FPS", precision=0)
            max_seconds = gr.Number(value=cfg.runtime.max_seconds, label="Max seconds", precision=0)
        output = gr.Textbox(value="results/output.mp4", label="Output path (local)")
        run = gr.Button("Generate (local)", variant="primary")
        gen_bar = gr.Slider(
            minimum=0,
            maximum=100,
            value=0,
            step=1,
            label="Generate progress",
            interactive=False,
        )
        logs = gr.Textbox(label="Log", lines=10, interactive=False)
        video = gr.Video(label="Result")
        status = gr.Textbox(label="Status", interactive=False)

        def _on_use(folder, q):
            dest = (folder or "").strip() or str(default_checkpoint_dir())
            apply_checkpoint_dir(dest)
            save_settings(checkpoint_dir=dest, quant=q)
            info = inspect_checkpoint_dir(dest)
            return dest, format_status(info)

        download_btn.click(
            iter_download_progress,
            inputs=[checkpoint, dl_motion, dl_lips, quant],
            outputs=[dl_bar, weight_status],
            show_progress="full",
        )
        use_btn.click(_on_use, inputs=[checkpoint, quant], outputs=[checkpoint, weight_status])
        checkpoint.submit(_on_use, inputs=[checkpoint, quant], outputs=[checkpoint, weight_status])
        run.click(
            iter_generate,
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
            ],
            outputs=[video, gen_bar, logs, status],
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
    demo.launch(server_name=host, server_port=port, share=False, inbrowser=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
