from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ai_guardian.vision import Detection, FaceAnalyser, ObjectDetector, object_features
from ai_guardian.vision.faces import FACE_3D, direction_to_angles, pose_from_landmarks


class FakeYolo:
    def predict(self, frame, conf, imgsz, classes, verbose):
        assert sorted(classes) == [0, 63, 67, 73]
        boxes = SimpleNamespace(
            cls=np.array([0.0, 67.0, 0.0, 2.0]), conf=np.array([0.9, 0.6, 0.4, 0.8]),
            xyxy=np.arange(16.0).reshape(4, 4),
        )
        return [SimpleNamespace(boxes=boxes)]


def test_yolo_wrapper_maps_coco_classes():
    found = ObjectDetector(model=FakeYolo()).detect(np.zeros((8, 8, 3), np.uint8))
    assert [d.label for d in found] == ["person", "phone", "person"]
    assert found[1].box == (4.0, 5.0, 6.0, 7.0)


def test_object_features_use_second_person():
    out = object_features([Detection("person", 0.9), Detection("person", 0.4), Detection("phone", 0.6)])
    assert out == {"phone_conf": 0.6, "book_conf": 0.0, "laptop_conf": 0.0, "extra_person_conf": 0.4}


def test_missing_ultralytics_message():
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="pip install"):
            ObjectDetector()
    else:
        pytest.skip("ultralytics is installed")


def test_angles_sign_convention():
    assert direction_to_angles(np.array([0.0, 0.0, -1.0])) == (0.0, 0.0)
    assert direction_to_angles(np.array([1.0, 0.0, -1.0]))[0] == pytest.approx(45)
    assert direction_to_angles(np.array([0.0, 1.0, -1.0]))[1] == pytest.approx(45)


@pytest.mark.parametrize("yaw,pitch", [(0, 0), (30, 0), (-25, 0), (0, 20), (20, -15)])
def test_pose_recovered_from_projected_landmarks(yaw, pitch):
    forward = np.array([0.0, 0.0, -1.0])
    turn_y, _ = cv2.Rodrigues(np.array([0.0, np.radians(-yaw), 0.0]))
    turn_x, _ = cv2.Rodrigues(np.array([np.radians(pitch), 0.0, 0.0]))
    rotation = turn_y @ turn_x
    expected = direction_to_angles(rotation @ forward)
    camera = np.array([[640, 0, 320], [0, 640, 240], [0, 0, 1.0]])
    rvec, _ = cv2.Rodrigues(rotation)
    points, _ = cv2.projectPoints(FACE_3D, rvec, np.array([20.0, -10.0, 600.0]), camera, None)
    measured = pose_from_landmarks(points.reshape(5, 2), (480, 640))
    np.testing.assert_allclose(measured, expected, atol=1.0)
    assert expected[0] == pytest.approx(yaw, abs=1) and expected[1] == pytest.approx(pitch, abs=2)


def test_degrades_without_model_files(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "data", SimpleNamespace(haarcascades=str(tmp_path)), raising=False)
    analyser = FaceAnalyser(str(tmp_path / "none.task"), str(tmp_path / "none.onnx"))
    assert analyser.backend == "none"
    assert not analyser.analyse(np.zeros((48, 64, 3), np.uint8)).available


def test_broken_model_file_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(cv2, "data", SimpleNamespace(haarcascades=str(tmp_path)), raising=False)
    broken = tmp_path / "broken.onnx"
    broken.write_bytes(b"not a model")
    assert FaceAnalyser(str(tmp_path / "none.task"), str(broken)).backend == "none"
