"""Lip-sync stage: MuseTalk 1.5 MLX on source frames + audio.

Neural core adapted from fusion-mlx musetalk_mlx (Apache-2.0).
Crop/paste adapted from dahai80/musetalk-mlx. Weights are local-only.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from talkingportrait_mlx.assets import locate_musetalk_dir, maybe_landmark_npz
from talkingportrait_mlx.config import AppConfig
from talkingportrait_mlx.face.crop import FaceCropper
from talkingportrait_mlx.face.detect import FaceDetector
from talkingportrait_mlx.face.mask import get_mask_provider
from talkingportrait_mlx.face.smooth import BBoxEMA
from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("lips")


class LipSyncStage:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self._pipe = None
        self._cropper = FaceCropper(size=cfg.lipsync.patch_size)
        self._detector: FaceDetector | None = None
        self._mask = get_mask_provider(cfg.blend.mask)
        self._bbox_ema = BBoxEMA(alpha=0.65)

    def _ensure_pipe(self):
        if self._pipe is not None:
            return
        dist = locate_musetalk_dir(self.cfg)
        log.info("loading MuseTalk 1.5 MLX from %s (no Hub download)", dist)
        from talkingportrait_mlx.lipsync.neural.pipeline_mlx import MuseTalkPipeline

        self._pipe = MuseTalkPipeline.from_pretrained_mlx(dist)
        try:
            self._pipe.astype(self._pipe.dtype)
        except Exception:
            pass
        self._detector = FaceDetector(maybe_landmark_npz())

    def refine(
        self,
        frames: Iterable[np.ndarray],
        audio: Path,
        fps: int,
    ) -> Iterator[np.ndarray]:
        self._ensure_pipe()
        import mlx.core as mx

        from talkingportrait_mlx.lipsync.audio_features import expected_frame_count, load_wav_16k

        wav = load_wav_16k(audio)
        chunks, _tail = self._pipe.encode_audio_from_wav(audio, fps=fps)
        n_audio = int(chunks.shape[0])
        max_n = min(n_audio, max(1, int(self.cfg.runtime.max_seconds * fps)))
        # expected_frame_count is a sanity check vs whisper windows
        n_est = expected_frame_count(len(wav), fps)
        n = min(max_n, n_est if n_est > 0 else max_n)
        batch = max(1, int(self.cfg.lipsync.batch_size))
        frame_list = [np.asarray(f) for f in frames]
        if not frame_list:
            raise ValueError("lip_only needs at least one source frame")

        latents = []
        bboxes = []
        bases = []
        for i in range(n):
            rgb = frame_list[i % len(frame_list)]
            if rgb.shape[2] == 3 and rgb.dtype == np.uint8:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            else:
                bgr = rgb
            lm = self._detector.landmarks(bgr) if self._detector else None
            patch, raw_box = self._cropper.crop(bgr, lm)
            bbox = self._bbox_ema.update(raw_box) or raw_box
            if bbox != raw_box:
                x1, y1, x2, y2 = bbox
                h, w = bgr.shape[:2]
                x0, y0 = max(0, x1), max(0, y1)
                x1c, y1c = min(w, x2), min(h, y2)
                if x1c > x0 and y1c > y0:
                    patch = cv2.resize(
                        bgr[y0:y1c, x0:x1c],
                        (self._cropper.size, self._cropper.size),
                        interpolation=cv2.INTER_AREA,
                    )
                    bbox = (x0, y0, x1c, y1c)
            lat = self._pipe.get_latents_for_unet(patch)
            latents.append(lat)
            bboxes.append(bbox)
            bases.append(bgr)

        stacked = mx.concatenate(latents, axis=0)
        audio_win = chunks[:n]
        dtype = getattr(self._pipe, "_dtype", mx.float16)
        faces = self._pipe.run_batched(
            stacked.astype(dtype),
            audio_win.astype(dtype),
            batch_size=batch,
        )
        for i in range(n):
            blended = self._mask.composite(
                bases[i],
                faces[i],
                bboxes[i],
                upper_boundary_ratio=self.cfg.blend.upper_boundary_ratio,
                expand=self.cfg.blend.expand,
            )
            yield cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)

    def unload(self) -> None:
        self._pipe = None
        self._detector = None
        self._bbox_ema.reset()
        try:
            import mlx.core as mx

            if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
                mx.metal.clear_cache()
        except Exception:
            pass
