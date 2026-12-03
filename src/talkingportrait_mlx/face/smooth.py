"""EMA smoothing for MuseTalk crop boxes after LivePortrait head motion."""

from __future__ import annotations


class BBoxEMA:
    """Exponential moving average on (x1, y1, x2, y2)."""

    def __init__(self, alpha: float = 0.65):
        self.alpha = float(min(1.0, max(0.0, alpha)))
        self.prev: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        self.prev = None

    def update(self, bbox: tuple[int, int, int, int] | None):
        if bbox is None:
            return self.prev
        if self.prev is None or self.alpha >= 1.0:
            self.prev = tuple(int(v) for v in bbox)
            return self.prev
        a = self.alpha
        sm = tuple(int(round(a * c + (1.0 - a) * p)) for c, p in zip(bbox, self.prev))
        x1, y1, x2, y2 = sm
        if x2 <= x1 or y2 <= y1:
            return self.prev
        self.prev = (x1, y1, x2, y2)
        return self.prev
