"""From noisy per-step probabilities to a few explainable flags.

risk = 1 - P(normal). A flag opens only when the *smoothed* risk crosses the
threshold and enough recent steps agree (persistence), and closes only when it
falls clearly below the threshold (hysteresis). Flags ask a human to look; they
are never a verdict.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from .. import CLASSES, STEP_SECONDS
from ..pipeline import FEATURES
from .windows import WINDOW

_COLUMN = {name: i for i, name in enumerate(FEATURES)}


@dataclass(frozen=True)
class RiskConfig:
    threshold: float = 0.6
    release_gap: float = 0.2  # the flag closes below threshold - release_gap
    smoothing: float = 0.45  # weight of the newest step in the moving average
    persistence: int = 4  # steps over the threshold ...
    span: int = 6  # ... among this many recent steps

    def __post_init__(self):
        if not 0 < self.threshold <= 1 or not 0 < self.smoothing <= 1:
            raise ValueError("threshold and smoothing must be in (0, 1]")
        if self.release_gap < 0 or not 1 <= self.persistence <= self.span:
            raise ValueError("need release_gap >= 0 and 1 <= persistence <= span")

    @property
    def release(self) -> float:
        """Closing level; stays above zero so that a flag can always close."""
        return max(self.threshold - self.release_gap, self.threshold / 2)


@dataclass
class Flag:
    """A stretch of time that a proctor should review. ``end`` is exclusive."""

    start: int
    end: int
    label: str
    peak: float
    reasons: list[str]

    def as_dict(self) -> dict:
        return {
            **asdict(self),
            "start_s": self.start * STEP_SECONDS,
            "end_s": self.end * STEP_SECONDS,
        }


def explain(label: str, recent: np.ndarray) -> list[str]:
    """Plain-language evidence for ``label`` from recent feature rows (N, F)."""
    n = len(recent)

    def col(name: str) -> np.ndarray:
        return recent[:, _COLUMN[name]]

    def seen(name: str, text: str) -> list[str]:
        values = col(name)
        hits = int((values > 0).sum())
        return [f"{text} in {hits} of {n} steps (best confidence {values.max():.2f})"] if hits else []

    def happened(name: str, text: str) -> list[str]:
        hits = int((col(name) > 0).sum())
        return [f"{text} in {hits} of {n} steps"] if hits else []

    known = col("face_known") > 0
    reasons: list[str] = []
    if label == "phone":
        reasons += seen("phone_conf", "phone-like object")
    elif label == "second_person":
        reasons += seen("extra_person_conf", "second person")
        if (col("face_count") > 1).any():
            reasons.append(f"up to {int(col('face_count').max())} faces")
    elif label == "looking_away" and known.any():
        if (missing := int((col("face_count")[known] < 1).sum())):
            reasons.append(f"no face found in {missing} of {n} steps")
        yaw = float(np.median(col("face_yaw_abs")[known]))
        if yaw >= 12:
            reasons.append(f"head turned about {yaw:.0f} degrees (median)")
    elif label == "talking" and col("audio_voiced").max() > 0:
        reasons.append(f"speech-like sound in {100 * col('audio_voiced').mean():.0f}% of the audio")
    elif label == "app_switch":
        reasons += happened("tab_hidden", "exam page not in focus")
        reasons += happened("blocked_app", "blocked application open")
        reasons += happened("screen_switch", "screen layout changed")
        reasons += happened("paste", "paste")
        reasons += happened("fullscreen_exit", "left full screen")
    return reasons or ["model score only; no single signal stands out"]


class RiskEngine:
    """Streaming gate: feed one step at a time, get newly opened flags back."""

    def __init__(self, config: RiskConfig = RiskConfig()):
        self.config = config
        self.reset()

    def reset(self) -> None:
        """Forget all evidence and flags; the settings stay."""
        self.smoothed = 0.0
        self.step_index = -1
        self.active: Flag | None = None
        self.flags: list[Flag] = []
        self._over: deque[bool] = deque(maxlen=self.config.span)
        self._proba: deque[np.ndarray] = deque(maxlen=self.config.span)
        self._features: deque[np.ndarray] = deque(maxlen=self.config.span)

    def set_threshold(self, threshold: float) -> None:
        self.config = RiskConfig(**{**asdict(self.config), "threshold": threshold})

    def update(self, proba: np.ndarray, features: np.ndarray) -> Flag | None:
        """Process one step; return the flag if one opened at this step."""
        if not np.isfinite(proba).all():
            raise ValueError("the scorer returned a probability that is not finite")
        self.step_index += 1
        cfg = self.config
        # Until the window is full it is padded with copies of the first step. Scale the
        # risk by the real share, or one odd first image would count as eight.
        real = min(1.0, (self.step_index + 1) / WINDOW)
        risk = real * (1.0 - float(proba[0]))
        self.smoothed += cfg.smoothing * (risk - self.smoothed)
        self._over.append(risk >= cfg.threshold)
        self._proba.append(np.asarray(proba))
        self._features.append(np.asarray(features))

        if self.active is not None:
            self.active.end = self.step_index + 1
            self.active.peak = max(self.active.peak, self.smoothed)
            if self.smoothed < cfg.release:
                self.active.end = self.step_index
                self.active = None
            return None
        if self.smoothed >= cfg.threshold and sum(self._over) >= cfg.persistence:
            label = CLASSES[1 + int(np.mean(self._proba, axis=0)[1:].argmax())]
            # Backdate to the first supporting step still in memory.
            start = self.step_index - len(self._over) + 1 + list(self._over).index(True)
            if self.flags:
                start = max(start, self.flags[-1].end)
            reasons = explain(label, np.array(self._features))
            self.active = Flag(start, self.step_index + 1, label, self.smoothed, reasons)
            self.flags.append(self.active)
            return self.active
        return None


def gate(proba: np.ndarray, features: np.ndarray, config: RiskConfig = RiskConfig()) -> list[Flag]:
    """Run the engine over a finished session."""
    engine = RiskEngine(config)
    for p, f in zip(proba, features):
        engine.update(p, f)
    return engine.flags


def ungated(proba: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """Naive alternative: every run of steps with risk >= threshold is a flag."""
    over = np.concatenate([[False], 1 - proba[:, 0] >= threshold, [False]])
    edges = np.flatnonzero(over[1:] != over[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]
