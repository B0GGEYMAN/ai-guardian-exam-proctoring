"""Face count and head pose with whichever backend is available.

Backends, in order of preference:

1. ``mediapipe``: Face Landmarker task file (count, pose, iris gaze offset)
2. ``yunet``: OpenCV YuNet ONNX file (count, pose from five landmarks)
3. ``haar``: Haar cascade bundled with OpenCV 4 (count only)

With none of them the analyser reports ``available=False`` and the pipeline
treats face signals as unknown, not as "no face". Head pose is a weak hint
about attention, not proof of anything.
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceState:
    available: bool = False
    count: int = 0
    yaw: float = 0.0  # degrees, + = towards the right of the image
    pitch: float = 0.0  # degrees, + = down
    pose_known: bool = False


# Generic 3D positions (mm) of the five YuNet landmarks: x right, y down, z away
# from the camera, for a face looking straight at it. Order: image-left eye,
# image-right eye, nose tip, image-left and image-right mouth corner.
FACE_3D = np.array(
    [(-32, -34, 28), (32, -34, 28), (0, 0, 0), (-26, 32, 24), (26, 32, 24)], np.float64
)


def direction_to_angles(forward: np.ndarray) -> tuple[float, float]:
    """Yaw and pitch of a facing direction in camera axes (x right, y down, z away)."""
    x, y, z = forward / (np.linalg.norm(forward) + 1e-12)
    return math.degrees(math.atan2(x, -z)), math.degrees(math.asin(np.clip(y, -1, 1)))


def pose_from_landmarks(points: np.ndarray, frame_shape: tuple[int, ...]) -> tuple[float, float] | None:
    """Yaw and pitch from five image landmarks, assuming a ~60 degree webcam."""
    h, w = frame_shape[:2]
    camera = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
    ok, rvec, tvec = cv2.solvePnP(
        FACE_3D, np.asarray(points, np.float64).reshape(-1, 1, 2), camera, None,
        flags=cv2.SOLVEPNP_SQPNP,
    )
    if not ok or tvec[2, 0] <= 0:
        return None
    rotation, _ = cv2.Rodrigues(rvec)
    return direction_to_angles(rotation @ np.array([0.0, 0.0, -1.0]))


class _MediaPipe:
    def __init__(self, path: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                num_faces=4,
                output_facial_transformation_matrixes=True,
            )
        )

    def __call__(self, frame: np.ndarray) -> FaceState:
        rgb = np.ascontiguousarray(frame[..., ::-1])
        result = self.landmarker.detect(
            self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        )
        if not result.face_landmarks:
            return FaceState(available=True)
        # MediaPipe axes are x right, y up, z towards the camera; the face looks
        # along +z. Convert to our camera axes by flipping y and z.
        matrix = np.asarray(result.facial_transformation_matrixes[0])[:3, :3]
        forward = matrix @ np.array([0.0, 0.0, 1.0])
        yaw, pitch = direction_to_angles(forward * (1, -1, -1))
        yaw += self._iris_yaw(result.face_landmarks[0])
        return FaceState(True, len(result.face_landmarks), yaw, pitch, True)

    @staticmethod
    def _iris_yaw(landmarks) -> float:
        """Rough extra yaw from iris position between the eye corners."""
        if len(landmarks) < 478:
            return 0.0
        offsets = []
        for iris, a, b in ((468, 33, 133), (473, 362, 263)):
            left, right = landmarks[a].x, landmarks[b].x
            if abs(right - left) > 1e-4:
                offsets.append((landmarks[iris].x - (left + right) / 2) / abs(right - left))
        return float(np.clip(np.mean(offsets) * 60, -25, 25)) if offsets else 0.0


class _YuNet:
    def __init__(self, path: Path):
        self.detector = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7)

    def __call__(self, frame: np.ndarray) -> FaceState:
        self.detector.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self.detector.detect(frame)
        if faces is None or len(faces) == 0:
            return FaceState(available=True)
        largest = max(faces, key=lambda f: f[2] * f[3])
        pose = pose_from_landmarks(largest[4:14].reshape(5, 2), frame.shape)
        return FaceState(True, len(faces), *(pose or (0.0, 0.0)), pose is not None)


class _Haar:
    def __init__(self, path: Path):
        self.cascade = cv2.CascadeClassifier(str(path))
        if self.cascade.empty():
            raise RuntimeError(f"cannot load cascade {path}")

    def __call__(self, frame: np.ndarray) -> FaceState:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        faces = self.cascade.detectMultiScale(gray, 1.1, 6, minSize=(48, 48))
        return FaceState(available=True, count=len(faces))


class FaceAnalyser:
    """Pick the best backend whose model file exists.

    Paths default to ``models/face_landmarker.task`` and ``models/yunet.onnx``;
    override them with arguments or AI_GUARDIAN_FACE_LANDMARKER / AI_GUARDIAN_YUNET.
    """

    def __init__(self, landmarker: str | None = None, yunet: str | None = None):
        landmarker = landmarker or os.getenv(
            "AI_GUARDIAN_FACE_LANDMARKER", "models/face_landmarker.task"
        )
        yunet = yunet or os.getenv("AI_GUARDIAN_YUNET", "models/yunet.onnx")
        cascades = getattr(getattr(cv2, "data", None), "haarcascades", "")
        options = [
            ("mediapipe", _MediaPipe, Path(landmarker)),
            ("yunet", _YuNet, Path(yunet)),
            ("haar", _Haar, Path(cascades) / "haarcascade_frontalface_default.xml"),
        ]
        self.backend, self._run = "none", None
        for name, factory, path in options:
            if not path.is_file():
                continue
            try:
                self._run = factory(path)
                self.backend = name
                break
            except Exception as exc:  # a broken optional backend must not stop the exam
                log.warning("face backend %s failed to load: %s", name, exc)
        if self._run is None:
            log.warning("no face model found: face signals are disabled (see README)")

    def analyse(self, frame: np.ndarray) -> FaceState:
        return self._run(frame) if self._run else FaceState()
