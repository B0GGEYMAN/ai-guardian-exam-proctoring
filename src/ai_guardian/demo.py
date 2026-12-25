"""Run the pipeline on a video file, a session folder or a synthetic session."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import CLASSES, STEP_SECONDS
from .audio import load_wav
from .audio.features import SAMPLE_RATE
from .fusion.model import predict_session
from .fusion.risk import RiskConfig, RiskEngine
from .pipeline import Observation
from .sessions import extract, iter_observations, read_meta, video_steps
from .synthetic import generate_observations


class Replay:
    """Observations read from disk again on every pass, so a long video needs little memory."""

    def __init__(self, read):
        self._read = read

    def __iter__(self):
        return self._read()


def read_source(source: str | None, audio: str | None = None, seed: int = 0):
    """(name, observations) from a video, a session folder or, with None, synthetic data."""
    if source is None:
        return f"synthetic seed {seed}", generate_observations(seed, 120)[0]
    path = Path(source)
    if path.is_dir():
        return read_meta(path).get("session_id", path.name), Replay(lambda: iter_observations(path))
    sound, size = load_wav(audio) if audio else None, int(SAMPLE_RATE * STEP_SECONDS)

    def steps():
        for t, frame in enumerate(video_steps(path)):
            yield Observation(
                frame=frame, audio=None if sound is None else sound[t * size : (t + 1) * size]
            )

    return path.name, Replay(steps)


def refuse_input_as_output(annotated: str | None, source: str | None, audio: str | None) -> None:
    """Writing the annotated video over a recording would destroy the recording."""
    if not annotated or not Path(annotated).exists():
        return
    inputs = [Path(p) for p in (source, audio) if p]
    if source and Path(source).is_dir():
        inputs += [p for stem in ("video", "screen", "audio") for p in Path(source).glob(f"{stem}.*")]
    if any(p.exists() and p.samefile(annotated) for p in inputs):
        raise ValueError(f"--annotated must not be one of the inputs: {annotated}")


def run_demo(name, observations, scorer, config=RiskConfig(), detector=None, faces=None,
             annotated: str | None = None) -> dict:
    """Score every step, gate the risk and optionally write an annotated video."""
    data = extract(name, observations, None, detector, faces)
    if not len(data):
        raise ValueError(f"{name}: no frames to analyse")
    proba = predict_session(scorer, data)
    engine, risks, active = RiskEngine(config), [], []
    for p, f in zip(proba, data.features):
        engine.update(p, f)
        risks.append(engine.smoothed)
        active.append(engine.active.label if engine.active else None)
    if annotated:
        _write_video(annotated, observations, proba, risks, active)
    return {
        "source": name,
        "seconds": len(data) * STEP_SECONDS,
        "scorer": scorer.name,
        "threshold": config.threshold,
        "peak_risk": float(max(risks)),
        "flags": [f.as_dict() for f in engine.flags],
    }


def _write_video(path: str, observations, proba, risks, active) -> None:
    h, w = next(iter(observations)).frame.shape[:2]
    scale = max(1, round(480 / w))
    w, h = w * scale, h * scale
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), 1 / STEP_SECONDS, (w, h + 40)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot write {path}")
    for o, p, risk, label in zip(observations, proba, risks, active):
        canvas = np.full((h + 40, w, 3), 30, np.uint8)
        canvas[:h] = cv2.resize(o.frame, (w, h), interpolation=cv2.INTER_NEAREST)
        text = f"risk {risk:.2f}  {CLASSES[int(p.argmax())]}" + (f"  REVIEW: {label}" if label else "")
        colour = (90, 120, 255) if label else (230, 230, 230)
        cv2.putText(canvas, text, (10, h + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
        writer.write(canvas)
    writer.release()
