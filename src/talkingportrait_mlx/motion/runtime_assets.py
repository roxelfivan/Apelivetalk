# Adapted from ivanfioravanti/fasterliveportrait-mlx (MIT).
# Human MLX motion runtime only; animal / Gradio / TTS omitted.
"""Resolve LivePortrait MLX weights from a local dir or Hugging Face cache.

This module never downloads multi-GB checkpoints unless TPM_ALLOW_WEIGHT_DOWNLOAD=1.
Use `scripts/download_weights.py` on a Mac when you actually want the files.
"""

from __future__ import annotations

import os
from pathlib import Path

from .utils.tqdm_utils import configure_tqdm_single_process

configure_tqdm_single_process()


DEFAULT_MLX_WEIGHTS_REPO = "ivanfioravanti/FasterLivePortrait-MLX-weights"

MLX_ALLOW_PATTERNS = (
    "liveportrait_mlx/*.npz",
    "JoyVASA/motion_generator/motion_generator_hubert_chinese_mlx.npz",
    "JoyVASA/audio_encoder/hubert_chinese_mlx.npz",
    "JoyVASA/motion_template/motion_template.pkl",
)


def allow_weight_download() -> bool:
    return os.environ.get("TPM_ALLOW_WEIGHT_DOWNLOAD", "").strip() in {"1", "true", "yes"}


def get_local_checkpoints_dir() -> Path | None:
    explicit = os.environ.get("TPM_CHECKPOINT_DIR") or os.environ.get("FLIP_CHECKPOINT_DIR")
    if not explicit:
        return None
    return Path(explicit).expanduser()


def runtime_repo_id() -> str:
    return os.environ.get("TPM_MOTION_WEIGHTS_REPO") or os.environ.get(
        "FLIP_MLX_WEIGHTS_REPO", DEFAULT_MLX_WEIGHTS_REPO
    )


def runtime_revision() -> str | None:
    return os.environ.get("TPM_MOTION_WEIGHTS_REVISION") or os.environ.get("FLIP_MLX_WEIGHTS_REVISION")


def _log(log, message: str) -> None:
    if log is not None:
        log.info(message)
    else:
        print(message)


def _snapshot_kwargs() -> dict:
    return {
        "repo_id": runtime_repo_id(),
        "repo_type": "model",
        "revision": runtime_revision(),
        "allow_patterns": list(MLX_ALLOW_PATTERNS),
    }


def locate_mlx_snapshot(*, log=None) -> Path:
    """Return a local snapshot path. Does not download unless explicitly allowed."""
    from huggingface_hub import snapshot_download

    kwargs = _snapshot_kwargs()
    try:
        path = snapshot_download(**kwargs, local_files_only=True)
        return Path(path)
    except Exception:
        if not allow_weight_download():
            raise FileNotFoundError(
                "LivePortrait MLX weights are not in the local Hugging Face cache. "
                "On an Apple Silicon Mac run `uv run python scripts/download_weights.py` "
                "once, or set TPM_CHECKPOINT_DIR. This process will not auto-download "
                "multi-GB weights. Set TPM_ALLOW_WEIGHT_DOWNLOAD=1 only if you intend that."
            ) from None
        _log(log, f"TPM_ALLOW_WEIGHT_DOWNLOAD=1: fetching {kwargs['repo_id']}")
        return Path(snapshot_download(**kwargs))


def download_mlx_snapshot(*, log=None) -> Path:
    return locate_mlx_snapshot(log=log)


def download_mlx_to_local(checkpoints_dir: Path, *, log=None) -> None:
    from huggingface_hub import snapshot_download

    if not allow_weight_download():
        raise FileNotFoundError(
            f"Missing checkpoints under {checkpoints_dir}. "
            "Run scripts/download_weights.py or set TPM_ALLOW_WEIGHT_DOWNLOAD=1."
        )
    _log(log, f"download MLX runtime weights -> {checkpoints_dir}")
    snapshot_download(
        **_snapshot_kwargs(),
        local_dir=checkpoints_dir,
    )


def resolve_checkpoint_path(path: str, checkpoint_root: Path | None) -> str:
    if not path:
        return path

    expanded = os.path.expanduser(os.fspath(path))
    if os.path.isabs(expanded):
        return expanded

    normalized = expanded.replace("\\", "/")
    for prefix in ("./checkpoints", "checkpoints"):
        if normalized == prefix:
            return str(checkpoint_root) if checkpoint_root is not None else expanded
        prefix_with_slash = f"{prefix}/"
        if normalized.startswith(prefix_with_slash):
            rel_path = normalized[len(prefix_with_slash):]
            return str(checkpoint_root / rel_path) if checkpoint_root is not None else expanded

    return expanded


def resolve_runtime_config(infer_cfg, *, checkpoint_root: Path | None):
    group = infer_cfg.get("models", None)
    if group is not None:
        for model_name in group:
            model_path = group[model_name].get("model_path", None)
            if isinstance(model_path, str):
                group[model_name].model_path = resolve_checkpoint_path(model_path, checkpoint_root)
            elif model_path is not None:
                for index, item in enumerate(model_path):
                    model_path[index] = resolve_checkpoint_path(item, checkpoint_root)

    joyvasa_models = infer_cfg.get("joyvasa_models", None)
    if joyvasa_models is not None:
        for key in ("motion_mlx_model_path", "audio_mlx_model_path", "motion_template_path"):
            if joyvasa_models.get(key, None):
                joyvasa_models[key] = resolve_checkpoint_path(joyvasa_models[key], checkpoint_root)

    return infer_cfg


def required_runtime_paths(infer_cfg, *, include_joyvasa: bool = True) -> list[str]:
    required: list[str] = []
    group = infer_cfg.get("models", None)
    if group is not None:
        for model_name in group:
            model_path = group[model_name].get("model_path", None)
            if isinstance(model_path, str):
                required.append(model_path)
            elif model_path is not None:
                required.extend(str(path) for path in model_path)

    if include_joyvasa:
        joyvasa_models = infer_cfg.get("joyvasa_models", None)
        if joyvasa_models is not None:
            for key in ("motion_mlx_model_path", "audio_mlx_model_path", "motion_template_path"):
                if joyvasa_models.get(key, None):
                    required.append(joyvasa_models[key])
    return required


def missing_runtime_paths(infer_cfg, *, include_joyvasa: bool = True) -> list[str]:
    return [
        path
        for path in required_runtime_paths(infer_cfg, include_joyvasa=include_joyvasa)
        if not os.path.exists(path)
    ]


def ensure_runtime_assets(infer_cfg, *, log=None, include_joyvasa: bool = True):
    from talkingportrait_mlx.errors import MissingWeightsError

    local_checkpoints_dir = get_local_checkpoints_dir()
    if local_checkpoints_dir is not None:
        resolve_runtime_config(infer_cfg, checkpoint_root=local_checkpoints_dir)
        missing = missing_runtime_paths(infer_cfg, include_joyvasa=include_joyvasa)
        if missing and allow_weight_download():
            _log(log, f"missing runtime assets under TPM_CHECKPOINT_DIR={local_checkpoints_dir}")
            download_mlx_to_local(local_checkpoints_dir, log=log)
            missing = missing_runtime_paths(infer_cfg, include_joyvasa=include_joyvasa)
        if missing:
            raise MissingWeightsError(
                "LivePortrait MLX weights missing under "
                f"{local_checkpoints_dir}. Missing: {', '.join(missing)}. "
                "Run scripts/download_weights.py on a Mac; this path does not auto-download."
            )
        return infer_cfg

    try:
        mlx_snapshot = locate_mlx_snapshot(log=log)
    except FileNotFoundError as exc:
        raise MissingWeightsError(str(exc)) from exc
    resolve_runtime_config(infer_cfg, checkpoint_root=mlx_snapshot)

    missing = missing_runtime_paths(infer_cfg, include_joyvasa=include_joyvasa)
    if missing:
        raise MissingWeightsError(
            "Cached LivePortrait MLX weights are incomplete. Missing: " + ", ".join(missing)
        )
    return infer_cfg
