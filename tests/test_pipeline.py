import numpy as np
import pytest

from ai_guardian import CLASSES
from ai_guardian.pipeline import FEATURES, FeatureExtractor, Observation
from ai_guardian.sessions import extract, label_runs, load_dataset, load_observations, save_session
from ai_guardian.synthetic import generate_observations, synthetic_dataset
from ai_guardian.vision import FaceState


def named(row):
    return dict(zip(FEATURES, row.tolist()))


def test_empty_observation_gives_neutral_finite_features():
    row = named(FeatureExtractor().step(Observation()))
    assert np.isfinite(list(row.values())).all()
    assert row["face_known"] == 0 and row["face_count"] == 1  # unknown is not "no face"


def test_unavailable_face_model_differs_from_no_face():
    extractor = FeatureExtractor()
    assert named(extractor.step(Observation(face=FaceState())))["face_known"] == 0
    seen = named(extractor.step(Observation(face=FaceState(available=True, count=0))))
    assert seen["face_known"] == 1 and seen["face_count"] == 0


def test_a_broken_reading_counts_as_missing():
    face = FaceState(available=True, count=1, yaw=float("nan"), pitch=float("inf"))
    row = named(FeatureExtractor().step(Observation(face=face)))
    assert row["face_yaw_abs"] == 0 and row["face_pitch"] == 0 and row["face_count"] == 1


def test_app_state_persists_until_cleared():
    extractor = FeatureExtractor()
    script = [["tab_hidden"], [], ["tab_visible"], [], ["blur", "focus"], [], ["blocked_app"], [], ["app_clear"]]
    rows = [named(extractor.step(Observation(events=e))) for e in script]
    assert [r["tab_hidden"] for r in rows] == [1, 1, 1, 0, 1, 0, 0, 0, 0]
    assert [r["blocked_app"] for r in rows] == [0, 0, 0, 0, 0, 0, 1, 1, 0]


def test_synthetic_data_is_reproducible_and_covers_classes(small_dataset):
    again = synthetic_dataset(3, steps=80, seed=7)  # a prefix: session i ignores the total
    for a, b in zip(small_dataset, again):
        np.testing.assert_array_equal(a.features, b.features)
        np.testing.assert_array_equal(a.frames, b.frames)
    present = set(np.concatenate([s.labels for s in small_dataset]))
    assert 0 in present and len(present) >= 4
    assert small_dataset[0].features.shape == (80, len(FEATURES))


def test_session_round_trip(tmp_path):
    observations, labels = generate_observations(5, steps=50)
    folder = tmp_path / "s1"
    save_session(folder, observations, labels, {"session_id": "s1", "source": "synthetic"})
    meta, loaded, loaded_labels = load_observations(folder)
    assert meta["session_id"] == "s1" and len(loaded) == 50
    np.testing.assert_array_equal(labels, loaded_labels)
    assert [o.events for o in loaded] == [o.events for o in observations]
    direct, disk = extract("s1", observations, labels), load_dataset(tmp_path)[0]
    exact = [FEATURES.index(n) for n in ("phone_conf", "face_yaw_abs", "tab_hidden", "audio_rms_db")]
    np.testing.assert_allclose(direct.features[:, exact], disk.features[:, exact], atol=0.2)  # 16-bit audio
    # Video compression changes pixels a little, not the picture.
    assert np.abs(direct.frames.astype(int) - disk.frames).mean() < 6


def test_loader_rejects_bad_labels_and_events(tmp_path):
    observations, labels = generate_observations(5, steps=20)
    save_session(tmp_path / "s", observations, labels, {"session_id": "s"})
    (tmp_path / "s" / "labels.csv").write_text("start_s,end_s,label\n0,1,cheater\n")
    with pytest.raises(ValueError, match="unknown label"):
        load_observations(tmp_path / "s")
    (tmp_path / "s" / "events.jsonl").write_text('{"t": 0, "type": "mystery"}\n')
    with pytest.raises(ValueError, match="unknown event"):
        load_observations(tmp_path / "s")
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "s")


@pytest.mark.parametrize(
    "name,text",
    [
        ("events.jsonl", '{"type": "paste"}\n'),
        ("events.jsonl", '[1]\n'),
        ("events.jsonl", '{"t": 1e999, "type": "paste"}\n'),
        ("labels.csv", "start,end,label\n0,1,phone\n"),
        ("labels.csv", "start_s,end_s,label\n0\n"),
        ("detections.jsonl", '{"objects": []}\n'),
    ],
)
def test_loader_names_the_file_with_a_mistake(tmp_path, name, text):
    observations, labels = generate_observations(5, steps=4)
    save_session(tmp_path / "s", observations, labels, {"session_id": "s"})
    (tmp_path / "s" / name).write_text(text)
    with pytest.raises(ValueError, match=name):
        load_observations(tmp_path / "s")


def test_a_typo_in_the_labels_is_reported_before_the_analysis(tmp_path, monkeypatch):
    observations, labels = generate_observations(5, steps=4)
    for name in ("a", "b"):
        save_session(tmp_path / name, observations, labels, {"session_id": name})
    (tmp_path / "b" / "labels.csv").write_text("start_s,end_s,label\n0,1,fone\n")
    monkeypatch.setattr(FeatureExtractor, "step", lambda *_: pytest.fail("analysed first"))
    with pytest.raises(ValueError, match="b.labels.csv: unknown label 'fone'"):
        load_dataset(tmp_path)


def test_label_runs():
    assert label_runs(np.array([0, 0, 2, 2, 0])) == [(0, 2), (2, 4), (4, 5)]
    assert label_runs(np.array([])) == []
    assert len(CLASSES) == 6
