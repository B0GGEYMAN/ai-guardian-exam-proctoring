"""YOLO object detection limited to the COCO classes that matter in an exam."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# COCO class id -> our name
EXAM_OBJECTS = {0: "person", 63: "laptop", 67: "phone", 73: "book"}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x1, y1, x2, y2


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLO model with COCO classes."""

    def __init__(self, weights: str = "yolov8n.pt", min_confidence: float = 0.25,
                 image_size: int = 640, model=None):
        if model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Object detection needs ultralytics: pip install 'ai-guardian[vision]'"
                ) from exc
            model = YOLO(weights)
        self.model, self.min_confidence, self.image_size = model, min_confidence, image_size

    def detect(self, frame: np.ndarray) -> list[Detection]:
        result = self.model.predict(
            frame, conf=self.min_confidence, imgsz=self.image_size,
            classes=list(EXAM_OBJECTS), verbose=False,
        )[0]
        return [
            Detection(EXAM_OBJECTS[int(c)], float(p), tuple(float(v) for v in box))
            for c, p, box in zip(result.boxes.cls, result.boxes.conf, result.boxes.xyxy)
            if int(c) in EXAM_OBJECTS
        ]


def object_features(detections: list[Detection]) -> dict[str, float]:
    """Best confidence per object; for people, the *second* best (an extra person)."""

    def ranked(label: str) -> list[float]:
        return sorted((d.confidence for d in detections if d.label == label), reverse=True)

    best = {name: (ranked(name) or [0.0])[0] for name in ("phone", "book", "laptop")}
    people = ranked("person")
    return {
        "phone_conf": best["phone"],
        "book_conf": best["book"],
        "laptop_conf": best["laptop"],
        "extra_person_conf": people[1] if len(people) > 1 else 0.0,
    }
