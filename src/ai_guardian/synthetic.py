"""Synthetic exam sessions. Nothing here is real data or a real person.

The generator draws a cartoon webcam scene, a fake desktop and a synthetic
audio track, and the normal extractors (KRCDS, DBS-KM, audio, screen) run on
that raw media. YOLO and face models cannot see cartoon objects, so their
outputs are *simulated* from the ground truth with misses, false alarms and
noise. Scores on this data say that the pipeline works, not how well it would
do in a real exam.

Hard cases built in on purpose, all labelled ``normal``: short glances away,
calculators mistaken for phones, a television or a passer-by talking, posters
detected as people, loud typing, brief accidental focus loss.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from . import CLASSES, STEP_SECONDS
from .audio.features import SAMPLE_RATE
from .pipeline import Observation
from .sessions import SessionData, extract
from .vision import Detection, FaceState

FRAME_SIZE = (160, 120)
SCREEN_SIZE = (160, 90)
NORMAL, PHONE, SECOND, AWAY, TALK, APP = range(len(CLASSES))


@dataclass
class _Style:
    """Per-session look, sound and sensor quality."""

    room: np.ndarray
    skin: tuple[int, int, int]
    shirt: tuple[int, int, int]
    noise: float
    hum: float
    pitch_hz: float
    resting_yaw: float
    restless: float
    detector_recall: float
    detector_fp: float
    voice_gain: float
    face_noise: float


def _style(rng: np.random.Generator) -> _Style:
    w, h = FRAME_SIZE
    coarse = rng.integers(60, 190, (5, 6, 3)).astype(np.uint8)
    room = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(4):  # shelves, posters
        x, y = rng.integers(0, w - 30), rng.integers(0, h // 2)
        colour = tuple(int(c) for c in rng.integers(30, 220, 3))
        cv2.rectangle(room, (int(x), int(y)), (int(x + 26), int(y + 18)), colour, -1)
    tone = rng.uniform(0.35, 1.0)
    return _Style(
        room=room,
        skin=(int(150 * tone), int(185 * tone), int(235 * tone)),
        shirt=tuple(int(c) for c in rng.integers(30, 210, 3)),
        noise=rng.uniform(1.0, 5.0),
        hum=10 ** rng.uniform(-3.2, -2.2),
        pitch_hz=rng.uniform(95, 230),
        resting_yaw=rng.normal(0, 5),
        restless=rng.uniform(0.3, 1.6),
        detector_recall=rng.uniform(0.5, 0.85),
        detector_fp=rng.uniform(0.01, 0.05),
        voice_gain=10 ** rng.uniform(-1.9, -1.0),
        face_noise=rng.uniform(3, 9),
    )


def _timeline(steps: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Labels per step plus a parallel track of harmless distractors."""
    labels = np.zeros(steps, np.int64)
    distract = np.zeros(steps, np.int64)
    t = int(rng.integers(8, 20))
    while t < steps - 8:
        if rng.random() < 0.5:
            length = int(rng.integers(7, 24))
            labels[t : t + length] = rng.integers(1, len(CLASSES))
        else:  # same kind of evidence, but short or weak, and labelled normal
            length = int(rng.integers(1, 5))
            distract[t : t + length] = rng.integers(1, len(CLASSES))
        t += length + int(rng.integers(6, 24))
    return labels, distract


def _speech(n: int, pitch: float, start: int, rng: np.random.Generator) -> np.ndarray:
    """Speech-like sound: harmonics under moving formants, syllabic rhythm, gaps."""
    t = (start + np.arange(n)) / SAMPLE_RATE
    f0 = pitch * (1 + 0.08 * np.sin(2 * np.pi * 0.9 * t))
    phase = 2 * np.pi * np.cumsum(f0) / SAMPLE_RATE
    first, second = rng.uniform(350, 800), rng.uniform(1000, 2200)
    out = np.zeros(n)
    for k in range(1, 18):
        f = k * pitch
        gain = np.exp(-(((f - first) / 180) ** 2)) + 0.5 * np.exp(-(((f - second) / 260) ** 2))
        out += (gain + 0.03) * np.sin(k * phase)
    envelope = np.clip(np.sin(2 * np.pi * rng.uniform(3, 5) * t + rng.uniform(0, 6)) + 0.4, 0, 1)
    return out * envelope * (rng.random() > 0.15)


def _audio(style: _Style, talk: float, typing: bool, t: int, rng: np.random.Generator) -> np.ndarray:
    n = int(SAMPLE_RATE * STEP_SECONDS)
    white = rng.normal(0, 1, n)
    out = style.hum * (0.5 * white + np.cumsum(white) / 40)
    if typing:
        for _ in range(rng.integers(1, 5)):
            at = int(rng.integers(0, n - 400))
            click = rng.normal(0, 1, 400) * np.exp(-np.arange(400) / 60)
            out[at : at + 400] += click * rng.uniform(0.01, 0.06)
    if talk > 0:
        out += talk * _speech(n, style.pitch_hz, t * n, rng)
    return np.clip(out, -1, 1).astype(np.float32)


def _person(image, x, y, scale, skin, shirt, yaw) -> None:
    cv2.ellipse(image, (x, y + int(62 * scale)), (int(42 * scale), int(34 * scale)), 0, 0, 360, shirt, -1)
    cv2.ellipse(image, (x, y), (int(19 * scale), int(25 * scale)), 0, 0, 360, skin, -1)
    cv2.ellipse(image, (x, y - int(12 * scale)), (int(20 * scale), int(15 * scale)), 0, 180, 360, (25, 25, 35), -1)
    shift = int(np.clip(yaw / 60, -1, 1) * 13 * scale)
    for side in (-7, 7):
        cv2.circle(image, (x + int(side * scale) + shift, y - int(2 * scale)), max(1, int(2.4 * scale)), (20, 20, 20), -1)


def _camera(style: _Style, pos, yaw, phone, visitor, light, rng) -> np.ndarray:
    image = style.room.copy()
    if visitor is not None:
        _person(image, int(visitor), 46, 0.7, (120, 150, 200), (90, 60, 60), 0)
    _person(image, int(pos[0]), int(pos[1]), 1.0, style.skin, style.shirt, yaw)
    if phone:
        x, y = int(pos[0] + 30), int(pos[1] + 38)
        cv2.rectangle(image, (x, y), (x + 10, y + 19), (25, 25, 25), -1)
        cv2.rectangle(image, (x + 2, y + 2), (x + 8, y + 16), (210, 190, 160), -1)
    noisy = image.astype(np.float32) * light + rng.normal(0, style.noise, image.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _desktop(seed: int, scroll: int, typed: int) -> np.ndarray:
    """A window layout chosen by ``seed`` with text lines that grow and scroll."""
    rng = np.random.default_rng(seed)
    w, h = SCREEN_SIZE
    image = np.full((h, w, 3), int(rng.integers(20, 250)), np.uint8)
    split = int(rng.integers(20, 90))
    cv2.rectangle(image, (split, 0), (w, h), tuple(int(c) for c in rng.integers(20, 250, 3)), -1)
    ink = 20 if image[h // 2, w - 2].mean() > 120 else 230
    widths = rng.integers(20, w - split - 6, 40)
    for row in range(9):
        width = widths[(row + scroll) % 40]
        cv2.rectangle(image, (split + 4, 8 + row * 9), (split + 4 + int(width), 10 + row * 9), (ink,) * 3, -1)
    cv2.rectangle(image, (split + 4, 86), (split + 4 + typed % (w - split - 8), 88), (ink,) * 3, -1)
    return image


def _detections(label, distract, style, rng) -> list[Detection]:
    """Simulated YOLO output: right most of the time, never perfectly."""
    found = [Detection("person", float(rng.uniform(0.6, 0.97)))]

    def seen(name: str, recall: float, low: float, high: float) -> None:
        if rng.random() < recall:
            found.append(Detection(name, float(rng.uniform(low, high))))

    if label == PHONE:
        seen("phone", style.detector_recall, 0.28, 0.9)
    if distract == PHONE:  # a calculator
        seen("phone", 0.7, 0.26, 0.75)
    if label == SECOND:
        seen("person", style.detector_recall, 0.3, 0.92)
    if distract == SECOND:  # a poster or someone passing the door
        seen("person", 0.7, 0.26, 0.75)
    seen("phone", style.detector_fp, 0.26, 0.6)
    seen("person", style.detector_fp, 0.26, 0.6)
    seen("book", 0.05, 0.26, 0.7)
    seen("laptop", 0.05, 0.26, 0.7)
    return found


def generate_observations(seed: int, steps: int = 120) -> tuple[list[Observation], np.ndarray]:
    """One synthetic session: raw media, events and simulated detector output."""
    rng = np.random.default_rng(seed)
    style = _style(rng)
    labels, distract = _timeline(steps, rng)
    pos = np.array([80.0, 48.0])
    visitor_x = rng.choice([22.0, 138.0])
    light, layout, scroll, typed = 1.0, int(rng.integers(1 << 30)), 0, 0
    exam_layout, away = layout, False
    out = []
    for t in range(steps):
        label, extra = int(labels[t]), int(distract[t])
        pos += rng.normal(0, style.restless, 2) + 0.15 * (np.array([80.0, 48.0]) - pos)
        light = float(np.clip(light + rng.normal(0, 0.015) + 0.1 * (1 - light), 0.7, 1.3))
        if rng.random() < 0.01:
            light *= rng.uniform(0.8, 1.2)  # a cloud, or a lamp

        # Yaw: looking away is large, but phone users glance down and normal people move.
        yaw = style.resting_yaw + rng.normal(0, 6)
        pitch = rng.normal(4, 5)
        side = 1 if (seed + t // 40) % 2 else -1
        if AWAY in (label, extra) and rng.random() < 0.85:
            yaw += side * rng.uniform(18, 48)
        if label == PHONE:
            pitch += rng.uniform(0, 18)
            yaw += side * rng.uniform(0, 14)
        if label == SECOND and rng.random() < 0.4:
            yaw += side * rng.uniform(10, 35)

        visible = SECOND in (label, extra) and rng.random() < 0.9
        visitor = visitor_x + rng.normal(0, 3) if visible else None
        frame = _camera(style, pos, yaw, label == PHONE and rng.random() < 0.85, visitor, light, rng)

        voice = 0.0
        if label == TALK:
            voice = style.voice_gain
        elif extra == TALK:  # television, neighbour
            voice = style.voice_gain * rng.uniform(0.2, 0.9)
        elif label == SECOND and rng.random() < 0.35:
            voice = style.voice_gain * 0.8
        typing = label in (NORMAL, APP) and rng.random() < 0.45
        audio = _audio(style, voice, typing, t, rng)

        events = []
        leaving = label == APP or extra == APP
        if leaving and not away:
            # The browser does not always notice (second device, overlay window).
            if rng.random() < 0.75:
                events += ["tab_hidden", "blur"]
            if label == APP and rng.random() < 0.35:
                events.append("blocked_app")
            events.append("window_change")
            layout = int(rng.integers(1 << 30))
        elif away and not leaving:
            events += ["tab_visible", "focus", "app_clear"]
            layout = exam_layout
        elif label == APP and rng.random() < 0.2:
            events.append("window_change")
            layout = int(rng.integers(1 << 30))
        if rng.random() < (0.08 if label == APP else 0.01):
            events.append("paste")
        if rng.random() < (0.06 if label == APP else 0.004):
            events.append("fullscreen_exit")
        away = leaving
        scroll += int(rng.random() < 0.15) * int(rng.integers(1, 5))
        typed += int(typing) * int(rng.integers(1, 6))

        count = int(rng.random() < 0.96)
        if visible and rng.random() < 0.6:
            count += 1
        face = FaceState(
            available=True,
            count=count,
            yaw=float(yaw + rng.normal(0, style.face_noise)) if count else 0.0,
            pitch=float(pitch + rng.normal(0, style.face_noise)) if count else 0.0,
            pose_known=count > 0,
        )
        out.append(
            Observation(
                frame=frame, audio=audio, screen=_desktop(layout, scroll, typed), events=events,
                detections=_detections(label, extra, style, rng), face=face,
            )
        )
    return out, labels


def _one(args: tuple[int, int]) -> SessionData:
    seed, steps = args
    observations, labels = generate_observations(seed, steps)
    return extract(f"synthetic-{seed:06d}", observations, labels)


def synthetic_dataset(
    sessions: int, steps: int = 120, seed: int = 0, jobs: int = 1
) -> list[SessionData]:
    """Generate and extract sessions; session i depends only on seed and i."""
    from joblib import Parallel, delayed

    children = np.random.SeedSequence(seed).generate_state(sessions)
    return Parallel(n_jobs=jobs)(delayed(_one)((int(s), steps)) for s in children)
