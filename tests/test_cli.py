import getpass
import json
import tracemalloc

import cv2
import numpy as np
import pytest

from ai_guardian import agent
from ai_guardian.cli import main
from ai_guardian.demo import read_source, run_demo
from ai_guardian.fusion.scorers import RuleScorer
from ai_guardian.server.store import Store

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


@pytest.mark.parametrize("folder", [False, True])
def test_a_long_video_does_not_have_to_fit_in_memory(tmp_path, folder):
    frames, size = 60, (1280, 720)
    session = tmp_path / "s"
    session.mkdir()
    (session / "meta.json").write_text("{}")
    writer = cv2.VideoWriter(
        str(session / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 2, size
    )
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i, np.uint8))
    writer.release()
    source = session if folder else session / "video.avi"
    tracemalloc.start()
    try:
        name, observations = read_source(str(source))
        result = run_demo(name, observations, RuleScorer(), annotated=str(tmp_path / "o.mp4"))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert result["seconds"] == frames / 2
    assert peak < frames * size[0] * size[1] * 3 / 4
    assert cv2.VideoCapture(str(tmp_path / "o.mp4")).get(cv2.CAP_PROP_FRAME_COUNT) == frames


def test_the_annotated_video_never_replaces_an_input(tmp_path, capsys):
    assert main(["synth", "--out", str(tmp_path), "--sessions", "1", "--steps", "20"]) == 0
    folder = next(tmp_path.iterdir())
    video, sound = folder / "video.avi", folder / "audio.wav"
    before = video.read_bytes(), sound.read_bytes()
    detour = folder / ".." / folder.name / "video.avi"
    for source, target in ((video, video), (video, detour), (video, sound), (folder, video)):
        command = ["demo", str(source), "--audio", str(sound), "--annotated", str(target)]
        assert main(command) == 2
        assert "--annotated" in capsys.readouterr().err
        assert (video.read_bytes(), sound.read_bytes()) == before


def test_demo_flags_something_in_synthetic_data(capsys):
    assert main(["demo", "--seed", "3"]) == 0
    flags = json.loads(capsys.readouterr().out)["flags"]
    assert flags and all(f["reasons"] for f in flags)


def test_errors_are_messages_not_tracebacks(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("AI_GUARDIAN_DB", str(tmp_path / "g.db"))
    assert main(["demo", str(tmp_path / "missing.mp4")]) == 2
    assert main(["serve"]) == 2
    assert "ai-guardian token" in capsys.readouterr().err


def test_the_token_command_and_the_server_name_the_database(tmp_path, capsys, monkeypatch):
    """In another folder, the default path is another database."""
    monkeypatch.setenv("AI_GUARDIAN_DB", "exam.db")
    folders = [tmp_path / "one", tmp_path / "two"]
    for folder in folders:
        folder.mkdir()
    monkeypatch.chdir(folders[0])
    assert main(["token"]) == 0
    assert str(folders[0] / "exam.db") in capsys.readouterr().out
    monkeypatch.chdir(folders[1])
    assert main(["serve"]) == 2
    assert str(folders[1] / "exam.db") in capsys.readouterr().err


def test_the_token_command_makes_a_token_that_the_server_accepts(tmp_path, capsys):
    path = str(tmp_path / "g.db")
    tokens = []
    for _ in range(2):
        assert main(["token", "--db", path]) == 0
        tokens.append(capsys.readouterr().out.split()[-1])
    store = Store(path)
    assert [store.check_proctor_token(t) for t in tokens] == [False, True]
    assert tokens[1] not in str(store._rows("SELECT * FROM settings"))


def test_purge_refuses_a_cutoff_in_the_future(tmp_path, capsys):
    """`--days -30` used to delete every session, running ones included."""
    path = str(tmp_path / "g.db")
    store = Store(path)
    store.add_student("S-1", "Test", "t@example.edu")
    store.open_session("S-1")
    for days in ("-30", "nan"):
        assert main(["purge", "--db", path, f"--days={days}"]) == 2
    assert len(store.sessions()) == 1
    assert main(["purge", "--db", path, "--days", "30"]) == 0


def test_add_student_refuses_a_name_that_cannot_check_in(tmp_path, capsys):
    path = str(tmp_path / "g.db")
    for name in ("", "  ", "x" * 81, "two\nlines"):
        assert main(["add-student", "S-1", name, "t@example.edu", "--db", path]) == 2
    assert main(["add-student", "S-1", "Test", "t@example.edu", "--db", path]) == 0


def test_the_agent_asks_for_the_token_without_showing_it(monkeypatch, capsys):
    """A token typed into the command would stay in the shell history."""
    used, prompts = [], []
    monkeypatch.setattr(agent, "run_agent", lambda server, session, token, blocklist: used.append(token))
    monkeypatch.setattr(getpass, "getpass", lambda prompt: prompts.append(prompt) or answer)
    monkeypatch.delenv("AI_GUARDIAN_SESSION_TOKEN", raising=False)
    answer = "\x16 \u00a0s3cret\r\n"  # an old Windows console sends \x16 for Ctrl+V
    assert main(["agent", "--session", "5e55"]) == 0
    assert used == ["s3cret"] and len(prompts) == 1
    answer = "\x16"
    assert main(["agent", "--session", "5e55"]) == 2
    monkeypatch.setenv("AI_GUARDIAN_SESSION_TOKEN", "from-env")
    assert main(["agent", "--session", "5e55"]) == 0
    assert used == ["s3cret", "from-env"] and len(prompts) == 2
    assert "s3cret" not in "".join(capsys.readouterr())


def test_cnn_lstm_without_tensorflow_explains(capsys, tmp_path):
    try:
        import tensorflow  # noqa: F401
    except ImportError:
        out = str(tmp_path / "m.keras")
        assert main(["train", "--model", "cnn_lstm", "--out", out, *SMALL]) == 2
        assert "ai-guardian[deep]" in capsys.readouterr().err
    else:
        pytest.skip("TensorFlow is installed")
