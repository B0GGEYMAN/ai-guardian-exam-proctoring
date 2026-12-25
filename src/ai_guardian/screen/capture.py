"""Screen features: how much changed, and does it look like a window switch?"""

from __future__ import annotations

import cv2
import numpy as np


class ScreenAnalyser:
    """Compare each screen image with the previous one.

    Typing and scrolling change a limited area; swapping windows changes most of
    the picture and its brightness layout at once.
    """

    def __init__(self, switch_change: float = 0.35, switch_layout: float = 0.08):
        self.switch_change, self.switch_layout = switch_change, switch_layout
        self._previous: np.ndarray | None = None

    def update(self, image: np.ndarray) -> dict[str, float]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        small = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
        previous, self._previous = self._previous, small
        if previous is None:
            return {"screen_change": 0.0, "screen_switch": 0.0}
        change = float((np.abs(small - previous) > 12).mean())
        coarse = [cv2.resize(x, (8, 5), interpolation=cv2.INTER_AREA) for x in (small, previous)]
        layout = float(np.abs(coarse[0] - coarse[1]).mean() / 255)
        switched = change > self.switch_change and layout > self.switch_layout
        return {"screen_change": change, "screen_switch": float(switched)}
