import pytest

from talkingportrait_mlx.face.mask import get_mask_provider
from talkingportrait_mlx.face.smooth import BBoxEMA


def test_bbox_ema_smooths_toward_new_box():
    ema = BBoxEMA(alpha=0.5)
    a = ema.update((0, 0, 10, 10))
    b = ema.update((10, 10, 20, 20))
    assert a == (0, 0, 10, 10)
    assert b == (5, 5, 15, 15)
    ema.reset()
    assert ema.update((1, 1, 3, 3)) == (1, 1, 3, 3)


def test_face_parse_mask_not_in_mvp():
    with pytest.raises(NotImplementedError):
        get_mask_provider("face_parse")
    assert get_mask_provider("landmark_lower") is not None
