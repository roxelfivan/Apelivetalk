"""Localhost Gradio UI. Binds 127.0.0.1 only; share links are disabled."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from talkingportrait_mlx.config import load_config
from talkingportrait_mlx.errors import PipelineNotReadyError, TalkingPortraitError
from talkingportrait_mlx.pipelines.orchestrator import TalkingPortraitPipeline
from talkingportrait_mlx.utils.ffmpeg import ensure_ffmpeg
from talkingportrait_mlx.utils.logging import get_logger, setup_logging

log = get_logger("webui")


def _generate(
    source,
    audio,
    driving,
    mode: str,
    output: str,
    quant: str,
):
    cfg = load_config(
        None,
        source=source,
        audio=audio,
        driving=driving,
        output=output or "results/output.mp4",
        mode=mode,
        musetalk_quant=quant,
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


def build_app():
    import gradio as gr

    cfg = load_config()
    with gr.Blocks(title="TalkingPortraitMLX") as demo:
        gr.Markdown(
            "# TalkingPortraitMLX\n"
            "Local Apple Silicon talking portrait (MLX). "
            "This UI never leaves your machine. "
            f"Open **http://{cfg.ui.host}:{cfg.ui.port}** only on this computer.\n\n"
            "Phase 2: `--mode motion` (LivePortrait) and `--mode lip_only` (MuseTalk) run locally. "
            "`motion_lip` compose is Phase 3. Weights stay on this machine (no auto-download)."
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
        quant = gr.Radio(choices=["fp16", "q8", "q4"], value="fp16", label="MuseTalk quantization")
        output = gr.Textbox(value="results/output.mp4", label="Output path (local)")
        run = gr.Button("Generate (local)")
        video = gr.Video(label="Result")
        status = gr.Textbox(label="Status", interactive=False)

        def _on_generate(src, aud, dri, md, out, q):
            src_path = Path(src) if isinstance(src, str) else (Path(src.name) if src else None)
            aud_path = Path(aud) if isinstance(aud, str) else (Path(aud.name) if aud else None)
            dri_path = Path(dri) if isinstance(dri, str) else (Path(dri.name) if dri else None)
            result, message = _generate(src_path, aud_path, dri_path, md, out, q)
            return result, message

        run.click(
            _on_generate,
            inputs=[source, audio, driving, mode, output, quant],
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
