"""Localhost Gradio UI. Binds 127.0.0.1 only; share links are disabled."""

from __future__ import annotations

import argparse
import logging
import queue
import sys
import threading
from pathlib import Path

from talkingportrait_mlx.config import load_config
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


def _as_path(value) -> Path | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return Path(value)
    name = getattr(value, "name", None)
    return Path(name) if name else None


def _generate(
    source,
    audio,
    driving,
    mode: str,
    output: str,
    quant: str,
    checkpoint_dir: str,
):
    folder = (checkpoint_dir or "").strip()
    if folder:
        apply_checkpoint_dir(folder)
        save_settings(checkpoint_dir=str(Path(folder).expanduser()), quant=quant)
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        driving=driving,
        output=output or "results/output.mp4",
        mode=mode,
        musetalk_quant=quant,
        checkpoint_dir=folder or None,
    )
    try:
        cfg.validate_inputs()
        ensure_ffmpeg()
        TalkingPortraitPipeline(cfg).run()
    except PipelineNotReadyError as exc:
        return None, str(exc)
    except (TalkingPortraitError, FileNotFoundError, ValueError) as exc:
        return None, str(exc)
    return str(cfg.output), "done"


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

    with gr.Blocks(title="TalkingPortraitMLX") as demo:
        gr.Markdown(
            "# TalkingPortraitMLX\n"
            "Local Apple Silicon talking portrait (MLX). "
            "This UI never leaves your machine. "
            f"Open **http://{cfg.ui.host}:{cfg.ui.port}** only on this computer.\n\n"
            "Phase 2: `--mode motion` and `--mode lip_only` run locally. "
            "`motion_lip` compose is Phase 3. Weights are **not** downloaded unless you click Download."
        )
        with gr.Accordion("Weights (local drive)", open=True):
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
        )
        quant = gr.Radio(
            choices=["fp16", "q8", "q4"],
            value=settings.get("quant") or "fp16",
            label="MuseTalk quantization",
        )
        output = gr.Textbox(value="results/output.mp4", label="Output path (local)")
        run = gr.Button("Generate (local)")
        video = gr.Video(label="Result")
        status = gr.Textbox(label="Status", interactive=False)

        def _on_generate(src, aud, dri, md, out, q, ckpt):
            result, message = _generate(
                _as_path(src),
                _as_path(aud),
                _as_path(dri),
                md,
                out,
                q,
                ckpt,
            )
            return result, message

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
            _on_generate,
            inputs=[source, audio, driving, mode, output, quant, checkpoint],
            outputs=[video, status],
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
