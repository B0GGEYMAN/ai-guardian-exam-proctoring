import json

import cv2
import pytest

from ai_guardian.cli import main

SMALL = ["--sessions", "3", "--steps", "40", "--jobs", "1"]


def test_synth_train_evaluate_demo(tmp_path, capsys):
    data, model = str(tmp_path / "data"), str(tmp_path / "b.joblib")
    assert main(["synth", "--out", data, "--sessions", "3", "--steps", "40", "--seed", "3"]) == 0
    assert main(["train", "--data", data, "--out", model]) == 0
    assert main(["evaluate", "rules", model, "--data", data, "--json", str(tmp_path / "r.json")]) == 0
    assert set(json.loads((tmp_path / "r.json").read_text())["reports"]) == {"rules", model}
    capsys.readouterr()

    folder = next((tmp_path / "data").iterdir())
    video = str(tmp_path / "out.mp4")
    assert main(["demo", str(folder), "--model", model, "--annotated", video]) == 0
    assert json.loads(capsys.readouterr().out)["seconds"] == 20
    assert cv2.VideoCapture(video).read()[0]

    # A bare video file with its soundtrack also works.
    command = ["demo", str(folder / "video.avi"), "--audio", str(folder / "audio.wav")]
    assert main(command) == 0
    assert json.loads(capsys.readouterr().out)["scorer"] == "rules"


def test_demo_flags_something_in_synthetic_data(capsys):
    assert main(["demo", "--seed", "3"]) == 0
    flags = json.loads(capsys.readouterr().out)["flags"]
    assert flags and all(f["reasons"] for f in flags)


def test_errors_are_messages_not_tracebacks(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("AI_GUARDIAN_PROCTOR_TOKEN", raising=False)
    assert main(["demo", str(tmp_path / "missing.mp4")]) == 2
    assert main(["serve"]) == 2
    assert "AI_GUARDIAN_PROCTOR_TOKEN" in capsys.readouterr().err


def test_cnn_lstm_without_tensorflow_explains(capsys, tmp_path):
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        out = str(tmp_path / "m.keras")
        assert main(["train", "--model", "cnn_lstm", "--out", out, *SMALL]) == 2
        assert "ai-guardian[deep]" in capsys.readouterr().err
    else:
        pytest.skip("TensorFlow is installed")
