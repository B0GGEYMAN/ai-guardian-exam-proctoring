"""Scorers that run without TensorFlow.

Every scorer has ``predict_proba(windows, frames=None)``: feature windows
(N, W, F) in, class probabilities (N, 6) in the order of ``CLASSES`` out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import CLASSES
from ..pipeline import FEATURES
from .windows import aggregate

_COLUMN = {name: i for i, name in enumerate(FEATURES)}


class RuleScorer:
    """Transparent, untrained rules; the server's default.

    Each class gets an evidence value in [0, 1] from window averages. The
    constants are hand-picked starting points, not calibrated probabilities.
    """

    name = "rules"

    def predict_proba(self, windows: np.ndarray, frames=None) -> np.ndarray:
        def mean(feature: str) -> np.ndarray:
            return windows[:, :, _COLUMN[feature]].mean(1)

        def ramp(value: np.ndarray, low: float, high: float) -> np.ndarray:
            return np.clip((value - low) / (high - low), 0, 1)

        known = mean("face_known")
        extra_face = known * ramp(mean("face_count"), 1.05, 1.6)
        no_face = known * ramp(1 - mean("face_count"), 0.3, 0.9)
        left_page = ramp(mean("tab_hidden") + mean("blocked_app"), 0.05, 0.6)
        evidence = np.stack(
            [
                ramp(mean("phone_conf"), 0.08, 0.5),
                np.maximum(ramp(mean("extra_person_conf"), 0.08, 0.5), extra_face),
                np.maximum(known * ramp(mean("face_yaw_abs"), 14, 32), no_face),
                ramp(mean("audio_voiced"), 0.05, 0.4),
                np.maximum(left_page, ramp(mean("screen_switch"), 0.1, 0.5)),
            ],
            axis=1,
        )
        normal = 1 - evidence.max(1, keepdims=True)
        share = evidence / np.maximum(evidence.sum(1, keepdims=True), 1e-9)
        return np.hstack([normal, share * (1 - normal)])


class AggregateBaseline:
    """Random forest on window statistics (no images)."""

    name = "baseline"

    def __init__(self, seed: int = 0, columns: list[int] | None = None):
        from sklearn.ensemble import RandomForestClassifier

        self.columns = columns
        self.model = RandomForestClassifier(
            300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )

    def _inputs(self, windows: np.ndarray) -> np.ndarray:
        return aggregate(windows if self.columns is None else windows[:, :, self.columns])

    def fit(self, windows: np.ndarray, labels: np.ndarray) -> "AggregateBaseline":
        self.model.fit(self._inputs(windows), labels)
        return self

    def predict_proba(self, windows: np.ndarray, frames=None) -> np.ndarray:
        out = np.zeros((len(windows), len(CLASSES)))
        out[:, self.model.classes_] = self.model.predict_proba(self._inputs(windows))
        return out

    def save(self, path: str | Path) -> None:
        import joblib

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"features": FEATURES, "classes": CLASSES, "scorer": self}, path, compress=3
        )

    @staticmethod
    def load(path: str | Path) -> "AggregateBaseline":
        """Load a saved baseline. joblib runs pickle: open only files you trust."""
        import joblib

        saved = joblib.load(path)
        if tuple(saved["features"]) != FEATURES or tuple(saved["classes"]) != CLASSES:
            raise ValueError(f"{path} was trained with a different feature or class list")
        scorer = saved["scorer"]
        # Threads speed up training. A prediction is so small that starting them costs more.
        scorer.model.n_jobs = 1
        return scorer


def load_scorer(path: str | Path | None):
    """Rules when no path is given, else a .joblib baseline or a .keras CNN-LSTM."""
    if not path:
        return RuleScorer()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"model file not found: {path}")
    if path.suffix == ".joblib":
        return AggregateBaseline.load(path)
    if path.suffix == ".keras":
        from .model import CnnLstmScorer

        return CnnLstmScorer.load(path)
    raise ValueError("model file must end in .joblib or .keras")
