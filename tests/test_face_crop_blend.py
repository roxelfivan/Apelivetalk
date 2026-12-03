import numpy as np

from talkingportrait_mlx.face.blend import paste_back
from talkingportrait_mlx.face.crop import FaceCropper, derive_face_bbox


def test_derive_bbox_five_points():
    lm = np.array(
        [[40, 40], [80, 40], [60, 55], [45, 80], [75, 80]],
        dtype=np.float32,
    )
    box = derive_face_bbox(lm)
    assert box is not None
    x1, y1, x2, y2 = box
    assert x2 > x1 and y2 > y1


def test_derive_bbox_68():
    lm = np.zeros((68, 2), dtype=np.float32)
    lm[:, 0] = np.linspace(10, 90, 68)
    lm[:, 1] = np.linspace(20, 100, 68)
    lm[29] = [50, 55]
    box = derive_face_bbox(lm)
    assert box is not None
    assert box[3] >= box[1]


def test_cropper_center_fallback():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    frame[40:80, 50:110] = 200
    patch, bbox = FaceCropper(size=64).crop(frame, landmarks=None)
    assert patch.shape == (64, 64, 3)
    assert len(bbox) == 4


def test_paste_back_changes_mouth_region():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    face = np.full((32, 32, 3), 255, dtype=np.uint8)
    out = paste_back(frame, face, (20, 20, 52, 52), upper_boundary_ratio=0.5, expand=1.2)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert int(out.sum()) > 0
