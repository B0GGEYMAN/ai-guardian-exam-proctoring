"""Runs only where TensorFlow is installed (see the `cnn-lstm` CI job)."""

import numpy as np
import pytest

pytest.importorskip("tensorflow")

from ai_guardian import CLASSES  # noqa: E402
from ai_guardian.cli import main  # noqa: E402
from ai_guardian.fusion.model import CnnLstmScorer, build_model, predict_session  # noqa: E402
from ai_guardian.fusion.scorers import load_scorer  # noqa: E402
from ai_guardian.fusion.windows import WINDOW  # noqa: E402
from ai_guardian.pipeline import FEATURES  # noqa: E402


def test_documented_shapes():
    model = build_model(np.random.default_rng(0).normal(size=(50, len(FEATURES))))
    out = model(
        {
            "frames": np.zeros((2, WINDOW, 48, 64, 3), "float32"),
            "features": np.zeros((2, WINDOW, len(FEATURES)), "float32"),
        }
    )
    assert out.shape == (2, len(CLASSES))
    np.testing.assert_allclose(np.asarray(out).sum(1), 1, atol=1e-5)


def test_learns_and_survives_saving(small_dataset, tmp_path):
    scorer, history = CnnLstmScorer.fit(small_dataset[1:], small_dataset[:1], epochs=4, verbose=0)
    assert history["loss"][-1] < history["loss"][0]
    before = predict_session(scorer, small_dataset[0])
    assert before.shape == (80, len(CLASSES))
    scorer.save(tmp_path / "m.keras")
    after = predict_session(load_scorer(tmp_path / "m.keras"), small_dataset[0])
    np.testing.assert_allclose(before, after, atol=1e-4)


def test_command_line_training(tmp_path, capsys):
    model = str(tmp_path / "cli.keras")
    size = ["--sessions", "3", "--steps", "40", "--jobs", "1"]
    assert main(["train", "--model", "cnn_lstm", "--epochs", "1", "--out", model, *size]) == 0
    assert main(["evaluate", model, "--thresholds", "0.6", *size]) == 0
    assert "full gate" in capsys.readouterr().out
