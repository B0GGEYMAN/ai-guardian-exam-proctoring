"""Turn raw observations into one feature vector per time step.

The same ``FeatureExtractor`` is used for synthetic data, recorded sessions,
the video demo and the live server, so there is one definition of each feature.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .audio import VoiceActivityDetector, audio_features
from .motion import krcds, motion_features
from .screen import ScreenAnalyser
from .segmentation import dbs_kmeans, segmentation_features
from .vision import Detection, FaceState, object_features

FEATURES = (
    "motion_mean", "motion_p95", "motion_moving", "motion_coherence", "motion_tau",
    "seg_k", "seg_entropy",
    "phone_conf", "book_conf", "laptop_conf", "extra_person_conf",
    "face_known", "face_count", "face_yaw_abs", "face_pitch",
    "audio_rms_db", "audio_zcr", "audio_centroid", "audio_flatness", "audio_voiced",
    "mfcc_0", "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4",
    "screen_change", "screen_switch",
    "window_change", "blocked_app", "tab_hidden", "paste", "fullscreen_exit",
)  # fmt: skip
# Columns that come from YOLO and the face model (simulated in synthetic data).
DETECTOR_FEATURES = FEATURES[7:15]

EVENT_TYPES = (
    "tab_hidden", "tab_visible", "blur", "focus", "paste", "fullscreen_exit",
    "fullscreen_enter", "window_change", "blocked_app", "app_clear",
)  # fmt: skip

THUMBNAIL = (64, 48)  # (width, height) of the CNN input
_MOTION_SIZE = (160, 120)
# Values used when a modality is missing; "quiet, unremarkable" rather than zero.
_NEUTRAL = {"motion_tau": 1.0, "face_count": 1.0, "audio_rms_db": -60.0, "seg_k": 2.0}
_NEUTRAL_ROW = np.array([_NEUTRAL.get(name, 0.0) for name in FEATURES], np.float32)


@dataclass
class Observation:
    """Everything seen in one time step. Any field may be missing."""

    frame: np.ndarray | None = None  # BGR uint8 webcam image
    audio: np.ndarray | None = None  # mono float32 at 16 kHz
    screen: np.ndarray | None = None  # BGR uint8
    events: list[str] = field(default_factory=list)  # names from EVENT_TYPES
    detections: list[Detection] | None = None  # supply to skip the detector
    face: FaceState | None = None  # supply to skip the face model


class FeatureExtractor:
    """Stateful per-session extractor; call ``step`` once per time step."""

    def __init__(self, detector=None, faces=None, segment_every: int = 4):
        self.detector, self.faces, self.segment_every = detector, faces, segment_every
        self.vad, self.screen = VoiceActivityDetector(), ScreenAnalyser()
        self._previous: np.ndarray | None = None
        self._segmentation: dict[str, float] = {}
        self._count = 0
        self._tab_hidden = self._blurred = self._blocked = False

    def _vision(self, obs: Observation, out: dict[str, float]) -> None:
        detections, face = obs.detections, obs.face
        if obs.frame is not None:
            gray = cv2.cvtColor(obs.frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, _MOTION_SIZE, interpolation=cv2.INTER_AREA)
            if self._previous is not None:
                out.update(motion_features(krcds(gray, self._previous)))
            self._previous = gray
            if self._count % self.segment_every == 0:
                small = cv2.resize(obs.frame, THUMBNAIL, interpolation=cv2.INTER_AREA)
                seg = dbs_kmeans(small, k_range=(2, 6), max_samples=400, n_init=1)
                self._segmentation = segmentation_features(seg)
            out.update(self._segmentation)
            if detections is None and self.detector is not None:
                detections = self.detector.detect(obs.frame)
            if face is None and self.faces is not None:
                face = self.faces.analyse(obs.frame)
        out.update(object_features(detections or []))
        if face is not None and face.available:
            out.update(
                face_known=1.0, face_count=float(face.count),
                face_yaw_abs=abs(face.yaw), face_pitch=face.pitch,
            )

    def _app(self, events: list[str], out: dict[str, float]) -> None:
        # A quick leave-and-return inside one step must still be visible.
        hidden = self._tab_hidden or self._blurred
        for event in events:
            if event == "tab_hidden":
                self._tab_hidden = True
            elif event == "tab_visible":
                self._tab_hidden = False
            elif event == "blur":
                self._blurred = True
            elif event == "focus":
                self._blurred = False
            elif event == "blocked_app":
                self._blocked = True
            elif event == "app_clear":
                self._blocked = False
        hidden = hidden or bool({"tab_hidden", "blur"} & set(events))
        out.update(
            tab_hidden=float(hidden),
            blocked_app=float(self._blocked or "blocked_app" in events),
            window_change=float("window_change" in events),
            paste=float("paste" in events),
            fullscreen_exit=float("fullscreen_exit" in events),
        )

    def step(self, obs: Observation) -> np.ndarray:
        """Return the feature vector (float32, order of ``FEATURES``)."""
        out = dict(zip(FEATURES, _NEUTRAL_ROW))
        self._vision(obs, out)
        if obs.audio is not None and len(obs.audio):
            out.update(audio_features(obs.audio, self.vad))
        if obs.screen is not None:
            out.update(self.screen.update(obs.screen))
        self._app(obs.events, out)
        self._count += 1
        row = np.array([out[name] for name in FEATURES], np.float32)
        # NaN would stay in every running average after it: treat it as a missing reading.
        return np.where(np.isfinite(row), row, _NEUTRAL_ROW)


def thumbnail(frame: np.ndarray | None) -> np.ndarray:
    """CNN input for one step: 48x64x3 uint8, black when there is no frame."""
    if frame is None:
        return np.zeros((THUMBNAIL[1], THUMBNAIL[0], 3), np.uint8)
    return cv2.resize(frame, THUMBNAIL, interpolation=cv2.INTER_AREA)
