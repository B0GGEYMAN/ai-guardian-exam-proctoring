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
from collections.abc import Iterable, Iterator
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

# What a wrong line in a hand-made file raises.
_MISTAKES = (ValueError, KeyError, TypeError, OverflowError)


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
        try:
            row = json.loads(line)
            kind, step = row["type"], int(float(row["t"]) / step_seconds)
        except _MISTAKES as exc:
            raise ValueError(f"{path}:{number}: not a valid event ({exc!r})") from exc
        if kind not in EVENT_TYPES:
            raise ValueError(f"{path}:{number}: unknown event type {kind!r}")
        events.setdefault(step, []).append(kind)
    return events


def _read_labels(path: Path) -> list[tuple[float, float, int]]:
    """(start, end, class) in seconds for every row."""
    incidents = []
    if not path.exists():
        return incidents
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                label, start, end = row["label"], float(row["start_s"]), float(row["end_s"])
            except _MISTAKES as exc:
                raise ValueError(f"{path}: need start_s, end_s and label ({exc!r})") from exc
            if label not in CLASSES:
                raise ValueError(f"{path}: unknown label {label!r}")
            incidents.append((start, end, CLASSES.index(label)))
    return incidents


def _step_labels(incidents: list[tuple[float, float, int]], steps: int) -> np.ndarray:
    labels = np.zeros(steps, np.int64)
    centres = (np.arange(steps) + 0.5) * STEP_SECONDS
    for start, end, label in incidents:
        labels[(centres >= start) & (centres < end)] = label
    return labels


def _read_detections(path: Path) -> list[tuple[list[Detection], FaceState]]:
    detections = []
    if not path.exists():
        return detections
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            objects = [Detection(d["label"], float(d["confidence"])) for d in row["objects"]]
            detections.append((objects, FaceState(**row["face"])))
        except _MISTAKES as exc:
            raise ValueError(f"{path}:{number}: not a valid detection ({exc!r})") from exc
    return detections


def read_meta(folder: str | Path) -> dict:
    meta = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8"))
    step = float(meta.get("step_seconds", STEP_SECONDS))
    if abs(step - STEP_SECONDS) > 1e-9:
        raise ValueError(f"{folder}: step_seconds must be {STEP_SECONDS}, got {step}")
    return meta


def iter_observations(folder: str | Path) -> Iterator[Observation]:
    """Read a session step by step: the frames of a whole exam do not fit in memory."""
    folder = Path(folder)
    video = next((folder / n for n in ("video.mp4", "video.avi") if (folder / n).exists()), None)
    if video is None:
        raise FileNotFoundError(f"{folder}: no video.mp4 or video.avi")
    size = int(SAMPLE_RATE * STEP_SECONDS)
    audio = load_wav(folder / "audio.wav") if (folder / "audio.wav").exists() else None
    screen_path = next(
        (folder / n for n in ("screen.mp4", "screen.avi") if (folder / n).exists()), None
    )
    screens = video_steps(screen_path) if screen_path else iter(())
    events = _read_events(folder / "events.jsonl", STEP_SECONDS)
    detections = _read_detections(folder / "detections.jsonl")
    for t, frame in enumerate(video_steps(video)):
        objects, face = detections[t] if t < len(detections) else (None, None)
        yield Observation(
            frame=frame,
            audio=audio[t * size : (t + 1) * size] if audio is not None else None,
            screen=next(screens, None),
            events=events.get(t, []),
            detections=objects,
            face=face,
        )


def load_observations(folder: str | Path) -> tuple[dict, list[Observation], np.ndarray]:
    """Read a short session folder at once into (meta, observations, labels)."""
    meta, observations = read_meta(folder), list(iter_observations(folder))
    incidents = _read_labels(Path(folder) / "labels.csv")
    return meta, observations, _step_labels(incidents, len(observations))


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
    session_id: str, observations: Iterable[Observation], labels: np.ndarray | None = None,
    detector=None, faces=None,
) -> SessionData:
    """Run the feature extractor over a whole session; without labels all steps are normal."""
    extractor = FeatureExtractor(detector, faces)
    features, frames = [], []
    for o in observations:
        features.append(extractor.step(o))
        frames.append(thumbnail(o.frame))
    return SessionData(
        session_id,
        np.array(features, np.float32).reshape(-1, len(FEATURES)),
        np.array(frames, np.uint8).reshape(-1, THUMBNAIL[1], THUMBNAIL[0], 3),
        np.zeros(len(features), np.int64) if labels is None else np.asarray(labels, np.int64),
    )


def load_dataset(root: str | Path, detector=None, faces=None) -> list[SessionData]:
    """Load every session folder below ``root``."""
    folders = sorted(p.parent for p in Path(root).glob("*/meta.json"))
    if not folders:
        raise FileNotFoundError(f"no session folders with meta.json under {root}")
    # Read all labels first: a typo should not surface after hours of video analysis.
    incidents = [_read_labels(folder / "labels.csv") for folder in folders]
    out = []
    for folder, rows in zip(folders, incidents):
        name = read_meta(folder).get("session_id", folder.name)
        data = extract(name, iter_observations(folder), None, detector, faces)
        data.labels = _step_labels(rows, len(data))
        out.append(data)
    return out
