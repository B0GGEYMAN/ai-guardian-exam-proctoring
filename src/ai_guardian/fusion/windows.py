"""Causal sliding windows: the label is that of the *last* step in the window."""

from __future__ import annotations

import numpy as np

WINDOW = 8  # steps, i.e. 4 seconds


def window_index(length: int, window: int = WINDOW) -> np.ndarray:
    """(length, window) row numbers; early windows repeat the first step."""
    return np.maximum(np.arange(length)[:, None] + np.arange(1 - window, 1), 0)


def feature_windows(features: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """(T, F) -> (T, window, F)."""
    return features[window_index(len(features), window)]


def aggregate(windows: np.ndarray) -> np.ndarray:
    """(N, W, F) -> (N, 5F): mean, spread, minimum, maximum and last value."""
    return np.concatenate(
        [windows.mean(1), windows.std(1), windows.min(1), windows.max(1), windows[:, -1]], axis=1
    )
