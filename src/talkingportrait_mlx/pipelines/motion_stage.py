"""Motion stage wrapper around FasterLivePortrait-MLX + JoyVASA.

Adapted from ivanfioravanti/fasterliveportrait-mlx (MIT). Human path only.
Weights are resolved locally; this stage does not download multi-GB Hub files.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from talkingportrait_mlx.config import PACKAGE_ROOT, AppConfig
from talkingportrait_mlx.errors import MissingWeightsError, NoFaceDetectedError
from talkingportrait_mlx.utils.logging import get_logger
from talkingportrait_mlx.utils.video import video_fps

log = get_logger("motion")

MASK_PATH = Path(__file__).resolve().parents[1] / "motion" / "assets" / "mask_template.png"
MLX_INFER_YAML = PACKAGE_ROOT / "configs" / "mlx_infer.yaml"


class MotionStage:
    """Source appearance + driving video or JoyVASA audio → paste-back RGB frames."""

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._pipe = None
        self._infer_cfg = None
        self._prepared = False

    def _need_joyvasa(self, driving: Path | None, audio: Path | None) -> bool:
        return audio is not None and driving is None

    def _build_infer_cfg(self, *, include_joyvasa: bool) -> object:
        from talkingportrait_mlx.motion.runtime_assets import ensure_runtime_assets
        from talkingportrait_mlx.motion.utils.mlx_profiles import apply_mlx_profile

        apply_mlx_profile(self.cfg.motion.profile)
        infer = OmegaConf.load(str(MLX_INFER_YAML))
        infer.infer_params.flag_pasteback = self.cfg.motion.paste_back
        infer.infer_params.flag_relative_motion = self.cfg.motion.relative_motion
        infer.infer_params.flag_stitching = self.cfg.motion.stitching
        infer.infer_params.flag_lip_retargeting = self.cfg.motion.lip_retargeting
        infer.infer_params.animation_region = self.cfg.motion.animation_region
        infer.infer_params.driving_option = self.cfg.motion.driving_option
        infer.infer_params.source_max_dim = self.cfg.runtime.source_max_dim
        infer.crop_params.src_dsize = self.cfg.motion.src_dsize
        infer.crop_params.src_scale = self.cfg.motion.src_scale
        infer.infer_params.mask_crop_path = str(MASK_PATH)
        ensure_runtime_assets(infer, log=log, include_joyvasa=include_joyvasa)
        return infer

    def _ensure_pipe(self, *, include_joyvasa: bool) -> None:
        if self._pipe is not None:
            return
        self._infer_cfg = self._build_infer_cfg(include_joyvasa=include_joyvasa)
        from talkingportrait_mlx.motion.pipelines.faster_live_portrait_pipeline import (
            FasterLivePortraitPipeline,
        )

        log.info("loading FasterLivePortrait-MLX human models (local weights)")
        self._pipe = FasterLivePortraitPipeline(cfg=self._infer_cfg, is_animal=False)

    def prepare_source(self, path: Path) -> None:
        include_joyvasa = self._need_joyvasa(self.cfg.driving, self.cfg.audio)
        self._ensure_pipe(include_joyvasa=include_joyvasa)
        ok = self._pipe.prepare_source(str(path))
        if not ok:
            detail = getattr(self._pipe, "prepare_source_error", None) or "no face detected"
            raise NoFaceDetectedError(f"source {path}: {detail}")
        self._prepared = True

    def generate_frames(
        self,
        driving: Path | None,
        audio: Path | None,
        fps: int,
    ) -> Iterator[np.ndarray]:
        if self.cfg.source is None:
            raise ValueError("source is required")
        if not self._prepared:
            self.prepare_source(self.cfg.source)

        max_frames = max(1, int(self.cfg.runtime.max_seconds * fps))
        if driving is not None:
            yield from self._frames_from_driving_video(driving, fps, max_frames)
            return
        if audio is not None:
            yield from self._frames_from_audio(audio, fps, max_frames)
            return
        raise ValueError("motion stage needs --driving or --audio")

    def _frames_from_driving_video(
        self, driving: Path, fps: int, max_frames: int
    ) -> Iterator[np.ndarray]:
        import cv2

        vcap = cv2.VideoCapture(str(driving))
        if not vcap.isOpened():
            raise FileNotFoundError(f"could not open driving video: {driving}")
        frame_ind = 0
        try:
            while frame_ind < max_frames:
                ok, frame = vcap.read()
                if not ok:
                    break
                dri_crop, out_crop, out_org, _info = self._pipe.run(
                    frame,
                    self._pipe.src_imgs[0],
                    self._pipe.src_infos[0],
                    first_frame=frame_ind == 0,
                    realtime=False,
                )
                frame_ind += 1
                if out_org is None:
                    log.warning("no face in driving frame %s; skipping", frame_ind)
                    continue
                yield np.asarray(out_org)
        finally:
            vcap.release()

    def _frames_from_audio(self, audio: Path, fps: int, max_frames: int) -> Iterator[np.ndarray]:
        from talkingportrait_mlx.motion.pipelines.joyvasa_audio_to_motion_pipeline import (
            JoyVASAAudio2MotionPipeline,
        )

        jcfg = self._infer_cfg.joyvasa_models
        joy = JoyVASAAudio2MotionPipeline(
            motion_mlx_model_path=jcfg.motion_mlx_model_path,
            audio_mlx_model_path=jcfg.audio_mlx_model_path,
            motion_template_path=jcfg.motion_template_path,
            cfg_mode=self._infer_cfg.infer_params.get("cfg_mode", "incremental"),
            cfg_scale=float(self._infer_cfg.infer_params.get("cfg_scale", 1.2)),
        )
        tgt = joy.gen_motion_sequence(str(audio))
        motions = tgt["motion"]
        eyes = tgt.get("c_eyes_lst") or []
        lips = tgt.get("c_lip_lst") or []
        n = min(len(motions), max_frames)
        dummy_eye = np.zeros((1, 2), dtype=np.float32)
        dummy_lip = np.zeros((1, 1), dtype=np.float32)
        for i in range(n):
            eye = eyes[i] if i < len(eyes) else dummy_eye
            lip = lips[i] if i < len(lips) else dummy_lip
            out_crop, out_org = self._pipe.run_with_pkl(
                [motions[i], eye, lip],
                self._pipe.src_imgs[0],
                self._pipe.src_infos[0],
                first_frame=i == 0,
                realtime=False,
            )
            if out_org is None:
                continue
            yield np.asarray(out_org)

    def unload(self) -> None:
        if self._pipe is not None:
            log.info("unloading LivePortrait / JoyVASA weights")
            self._pipe.clean_models()
            self._pipe = None
            self._prepared = False
        try:
            import mlx.core as mx

            if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass
