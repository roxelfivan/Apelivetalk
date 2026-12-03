"""YAML + dataclass config for TalkingPortraitMLX."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from omegaconf import OmegaConf

Mode = Literal["motion_lip", "lip_only", "motion"]
Quantization = Literal["fp16", "q8", "q4"]
ANIMATION_REGIONS = ("all", "pose", "exp", "lip", "eyes")
DRIVING_OPTIONS = ("expression-friendly", "pose-friendly")
MLX_PROFILE_CHOICES = ("quality", "speed", "turbo", "ultra", "reference", "custom")

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PACKAGE_ROOT / "configs" / "default.yaml"


@dataclass
class RuntimeConfig:
    fps: int = 25
    source_max_dim: int = 1280
    max_seconds: int = 60
    output_height: int = 512
    sequential_unload: bool = True


@dataclass
class MotionConfig:
    enabled: bool = True
    profile: str = "quality"
    paste_back: bool = True
    relative_motion: bool = True
    stitching: bool = True
    lip_retargeting: bool = False
    animation_region: str = "all"
    driving_option: str = "expression-friendly"
    src_dsize: int = 512
    src_scale: float = 2.3
    weights_repo: str = "ivanfioravanti/FasterLivePortrait-MLX-weights"


@dataclass
class LipSyncConfig:
    enabled: bool = True
    patch_size: int = 256
    batch_size: int = 8
    quantization: Quantization = "fp16"
    weights_repo: str = "mlx-community/MuseTalk-1.5-fp16"
    whisper_window_frames: int = 50


@dataclass
class BlendConfig:
    upper_boundary_ratio: float = 0.5
    expand: float = 1.5
    mask: str = "landmark_lower"


@dataclass
class UIConfig:
    host: str = "127.0.0.1"
    port: int = 7860
    share: bool = False
    checkpoint_dir: str = ""


@dataclass
class AppConfig:
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    lipsync: LipSyncConfig = field(default_factory=LipSyncConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    source: Path | None = None
    audio: Path | None = None
    driving: Path | None = None
    output: Path = Path("results/output.mp4")
    mode: Mode = "motion_lip"

    def validate_inputs(self) -> None:
        if self.source is None:
            raise ValueError("source image or video is required")
        if not self.source.exists():
            raise FileNotFoundError(f"source not found: {self.source}")
        if self.mode == "lip_only" and self.audio is None:
            raise ValueError("lip_only mode requires --audio")
        if self.mode == "motion_lip" and self.audio is None and self.driving is None:
            raise ValueError("motion_lip mode requires --audio and/or --driving")
        if self.mode == "motion" and self.driving is None and self.audio is None:
            raise ValueError("motion mode requires --driving or --audio (JoyVASA)")
        if self.audio is not None and not self.audio.exists():
            raise FileNotFoundError(f"audio not found: {self.audio}")
        if self.driving is not None and not self.driving.exists():
            raise FileNotFoundError(f"driving video not found: {self.driving}")
        if self.lipsync.quantization not in ("fp16", "q8", "q4"):
            raise ValueError(f"unsupported quantization: {self.lipsync.quantization}")
        if self.runtime.fps <= 0:
            raise ValueError("fps must be positive")
        if self.motion.animation_region not in ANIMATION_REGIONS:
            raise ValueError(f"animation_region must be one of {ANIMATION_REGIONS}")
        if self.motion.driving_option not in DRIVING_OPTIONS:
            raise ValueError(f"driving_option must be one of {DRIVING_OPTIONS}")
        if self.motion.profile not in MLX_PROFILE_CHOICES:
            raise ValueError(f"motion profile must be one of {MLX_PROFILE_CHOICES}")


def load_config(path: str | Path | None = None, **overrides) -> AppConfig:
    """Load YAML defaults, then apply optional CLI overrides."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")
    raw = OmegaConf.load(str(cfg_path))
    merged = OmegaConf.merge(
        OmegaConf.structured(
            {
                "runtime": RuntimeConfig(),
                "motion": MotionConfig(),
                "lipsync": LipSyncConfig(),
                "blend": BlendConfig(),
                "ui": UIConfig(),
            }
        ),
        raw,
    )
    container = OmegaConf.to_container(merged, resolve=True)
    app = AppConfig(
        runtime=RuntimeConfig(**container["runtime"]),
        motion=MotionConfig(**container["motion"]),
        lipsync=LipSyncConfig(**container["lipsync"]),
        blend=BlendConfig(**container["blend"]),
        ui=UIConfig(**container["ui"]),
    )
    for key, value in overrides.items():
        if value is None:
            continue
        if key == "source":
            app.source = Path(value)
        elif key == "audio":
            app.audio = Path(value)
        elif key == "driving":
            app.driving = Path(value)
        elif key == "output":
            app.output = Path(value)
        elif key == "mode":
            app.mode = value
        elif key == "fps":
            app.runtime.fps = int(value)
        elif key == "max_seconds":
            app.runtime.max_seconds = int(value)
        elif key == "musetalk_quant":
            app.lipsync.quantization = value
            if value == "q8":
                app.lipsync.weights_repo = "mlx-community/MuseTalk-1.5-q8"
            elif value == "q4":
                app.lipsync.weights_repo = "mlx-community/MuseTalk-1.5-q4"
            else:
                app.lipsync.weights_repo = "mlx-community/MuseTalk-1.5-fp16"
        elif key == "batch_size":
            app.lipsync.batch_size = int(value)
        elif key == "checkpoint_dir":
            from talkingportrait_mlx.weights_store import apply_checkpoint_dir

            app.ui.checkpoint_dir = str(value)
            apply_checkpoint_dir(value)
        elif key == "animation_region":
            app.motion.animation_region = str(value)
        elif key == "driving_option":
            app.motion.driving_option = str(value)
        elif key == "relative_motion":
            app.motion.relative_motion = bool(value)
        elif key == "stitching":
            app.motion.stitching = bool(value)
        elif key == "profile":
            app.motion.profile = str(value)
    return app
