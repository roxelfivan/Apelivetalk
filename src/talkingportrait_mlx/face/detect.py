"""Face landmarks for MuseTalk crops.

Prefers FasterLivePortrait-MLX landmark weights when present; otherwise Haar
cascades seed a 5-point box (no extra Hub download).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from talkingportrait_mlx.utils.logging import get_logger

log = get_logger("face.detect")


class FaceDetector:
    def __init__(self, landmark_npz: Path | None = None):
        self._mlx = None
        if landmark_npz is not None and Path(landmark_npz).exists():
            from talkingportrait_mlx.motion.models.mlx_face_analysis_model import (
                MlxFaceAnalysisModel,
            )

            self._mlx = MlxFaceAnalysisModel(model_path=str(landmark_npz), max_num_faces=1)
            log.info("using FLP MLX landmarks from %s", landmark_npz)

    def landmarks(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        if self._mlx is not None:
            faces = self._mlx.predict(frame_bgr)
            if faces:
                return np.asarray(faces[0], dtype=np.float32)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_alt2.xml")
        )
        rects = cascade.detectMultiScale(gray, 1.1, 3, minSize=(48, 48))
        if len(rects) == 0:
            return None
        x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
        return np.array(
            [
                [x + 0.35 * w, y + 0.42 * h],
                [x + 0.65 * w, y + 0.42 * h],
                [x + 0.50 * w, y + 0.58 * h],
                [x + 0.40 * w, y + 0.76 * h],
                [x + 0.60 * w, y + 0.76 * h],
            ],
            dtype=np.float32,
        )
