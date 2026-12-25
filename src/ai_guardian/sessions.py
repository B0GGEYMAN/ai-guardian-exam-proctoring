"""On-disk session format and the feature dataset built from it.

A session is a folder (full description in docs/data_format.md)::

    meta.json         {"session_id", "source", "step_seconds"}
    video.mp4         webcam (or video.avi)
    audio.wav         optional, any rate, mono or stereo
    screen.mp4        optional
    events.jsonl      optional, {"t": seconds, "type": EVENT_TYPES}
    labels.csv        start_s,end_s,label  (uncovered time is "normal")
    detections.jsonl  optional, cached detector output per step
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.io import wavfile

from . import CLASSES, STEP_SECONDS
from .audio import load_wav
from .audio.features import SAMPLE_RATE
from .pipeline import EVENT_TYPES, FEATURES, THUMBNAIL, FeatureExtractor, Observation, thumbnail
from .vision import Detection, FaceState


@dataclass
class SessionData:
    """Model-ready session: one row per time step."""

    session_id: str
    features: np.ndarray  # (T, F) float32
    frames: np.ndarray  # (T, 48, 64, 3) uint8
    labels: np.ndarray  # (T,) int64

    def __len__(self) -> int:
        return len(self.labels)


def video_steps(path: str | Path, step_seconds: float = STEP_SECONDS) -> Iterator[np.ndarray]:
    """Yield one frame per time step from a video file."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open video {path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        index = emitted = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            while index / fps + 1e-6 >= emitted * step_seconds:
                yield frame
                emitted += 1
            index += 1
    finally:
        capture.release()


def _read_events(path: Path, step_seconds: float) -> dict[int, list[str]]:
    events: dict[int, list[str]] = {}
    if not path.exists():
        return events
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") not in EVENT_TYPES:
            raise ValueError(f"{path}:{number}: unknown event type {row.get('type')!r}")
        events.setdefault(int(float(row["t"]) / step_seconds), []).append(row["type"])
    return events


def _read_labels(path: Path, steps: int, step_seconds: float) -> np.ndarray:
    labels = np.zeros(steps, np.int64)
    if not path.exists():
        return labels
    centres = (np.arange(steps) + 0.5) * step_seconds
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["label"] not in CLASSES:
                raise ValueError(f"{path}: unknown label {row['label']!r}")
            inside = (centres >= float(row["start_s"])) & (centres < float(row["end_s"]))
            labels[inside] = CLASSES.index(row["label"])
    return labels


def _parse_detections(line: str) -> tuple[list[Detection], FaceState]:
    row = json.loads(line)
    objects = [Detection(d["label"], float(d["confidence"])) for d in row["objects"]]
    return objects, FaceState(**row["face"])


def load_observations(folder: str | Path) -> tuple[dict, list[Observation], np.ndarray]:
    """Read a session folder into (meta, observations, labels)."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    step = float(meta.get("step_seconds", STEP_SECONDS))
    if abs(step - STEP_SECONDS) > 1e-9:
        raise ValueError(f"{folder}: step_seconds must be {STEP_SECONDS}, got {step}")
    video = next((folder / n for n in ("video.mp4", "video.avi") if (folder / n).exists()), None)
    if video is None:
        raise FileNotFoundError(f"{folder}: no video.mp4 or video.avi")
    frames = list(video_steps(video, step))
    steps, size = len(frames), int(SAMPLE_RATE * step)
    audio = load_wav(folder / "audio.wav") if (folder / "audio.wav").exists() else None
    screen_path = next(
        (folder / n for n in ("screen.mp4", "screen.avi") if (folder / n).exists()), None
    )
    screens = list(video_steps(screen_path, step)) if screen_path else []
    events = _read_events(folder / "events.jsonl", step)
    cached = folder / "detections.jsonl"
    detections = (
        [_parse_detections(x) for x in cached.read_text(encoding="utf-8").splitlines() if x.strip()]
        if cached.exists()
        else []
    )
    observations = []
    for t in range(steps):
        objects, face = detections[t] if t < len(detections) else (None, None)
        observations.append(
            Observation(
                frame=frames[t],
                audio=audio[t * size : (t + 1) * size] if audio is not None else None,
                screen=screens[t] if t < len(screens) else None,
                events=events.get(t, []),
                detections=objects,
                face=face,
            )
        )
    return meta, observations, _read_labels(folder / "labels.csv", steps, step)


def save_session(
    folder: str | Path, observations: list[Observation], labels: np.ndarray, meta: dict
) -> None:
    """Write observations in the documented folder format."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"step_seconds": STEP_SECONDS, **meta}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for name in ("frame", "screen"):
        images = [getattr(o, name) for o in observations]
        if any(image is None for image in images) or not images:
            continue
        h, w = images[0].shape[:2]
        target = folder / ("video.avi" if name == "frame" else "screen.avi")
        writer = cv2.VideoWriter(
            str(target), cv2.VideoWriter_fourcc(*"MJPG"), 1 / STEP_SECONDS, (w, h)
        )
        if not writer.isOpened():
            raise RuntimeError(f"cannot write {target}")
        for image in images:
            writer.write(image)
        writer.release()
    if all(o.audio is not None for o in observations):
        audio = np.concatenate([o.audio for o in observations])
        pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
        wavfile.write(folder / "audio.wav", SAMPLE_RATE, pcm)
    with (folder / "events.jsonl").open("w", encoding="utf-8") as handle:
        for t, o in enumerate(observations):
            for event in o.events:
                handle.write(json.dumps({"t": t * STEP_SECONDS, "type": event}) + "\n")
    if all(o.detections is not None and o.face is not None for o in observations):
        with (folder / "detections.jsonl").open("w", encoding="utf-8") as handle:
            for o in observations:
                objects = [
                    {"label": d.label, "confidence": round(d.confidence, 4)} for d in o.detections
                ]
                handle.write(json.dumps({"objects": objects, "face": vars(o.face)}) + "\n")
    with (folder / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_s", "end_s", "label"])
        for start, end in label_runs(labels):
            if labels[start]:
                writer.writerow(
                    [start * STEP_SECONDS, end * STEP_SECONDS, CLASSES[int(labels[start])]]
                )


def label_runs(values: np.ndarray) -> list[tuple[int, int]]:
    """Half-open [start, end) runs of equal values."""
    values = np.asarray(values)
    if len(values) == 0:
        return []
    cuts = np.flatnonzero(np.diff(values)) + 1
    edges = [0, *cuts.tolist(), len(values)]
    return list(zip(edges[:-1], edges[1:]))


def extract(
    session_id: str, observations: list[Observation], labels: np.ndarray, detector=None, faces=None
) -> SessionData:
    """Run the feature extractor over a whole session."""
    extractor = FeatureExtractor(detector, faces)
    features = [extractor.step(o) for o in observations]
    frames = [thumbnail(o.frame) for o in observations]
    return SessionData(
        session_id,
        np.array(features, np.float32).reshape(-1, len(FEATURES)),
        np.array(frames, np.uint8).reshape(-1, THUMBNAIL[1], THUMBNAIL[0], 3),
        np.asarray(labels, np.int64),
    )


def load_dataset(root: str | Path, detector=None, faces=None) -> list[SessionData]:
    """Load every session folder below ``root``."""
    folders = sorted(p.parent for p in Path(root).glob("*/meta.json"))
    if not folders:
        raise FileNotFoundError(f"no session folders with meta.json under {root}")
    out = []
    for folder in folders:
        meta, observations, labels = load_observations(folder)
        out.append(
            extract(meta.get("session_id", folder.name), observations, labels, detector, faces)
        )
    return out
