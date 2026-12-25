import numpy as np
import pytest

from ai_guardian import CLASSES
from ai_guardian.evaluation import evaluate, flag_metrics, report_markdown
from ai_guardian.fusion.risk import RiskConfig, RiskEngine, explain, gate, ungated
from ai_guardian.fusion.scorers import AggregateBaseline, RuleScorer, load_scorer
from ai_guardian.fusion.windows import aggregate, feature_windows, window_index
from ai_guardian.pipeline import FEATURES, FeatureExtractor, Observation

NEUTRAL = FeatureExtractor().step(Observation())


def row(**values):
    out = NEUTRAL.copy()
    for name, value in values.items():
        out[FEATURES.index(name)] = value
    return out


def proba(risks, label="phone"):
    out = np.zeros((len(risks), len(CLASSES)))
    out[:, 0] = 1 - np.asarray(risks)
    out[:, CLASSES.index(label)] = risks
    return out


def run(risks, config=RiskConfig()):
    return gate(proba(risks), np.repeat(NEUTRAL[None], len(risks), 0), config)


def test_windows_are_causal():
    index = window_index(10, 4)
    assert index[0].tolist() == [0, 0, 0, 0] and index[5].tolist() == [2, 3, 4, 5]
    windows = feature_windows(np.arange(20.0).reshape(10, 2), 4)
    assert aggregate(windows).shape == (10, 10)


@pytest.mark.parametrize(
    "values,expected",
    [
        ({}, "normal"),
        ({"phone_conf": 0.7}, "phone"),
        ({"extra_person_conf": 0.7}, "second_person"),
        ({"face_known": 1, "face_yaw_abs": 40}, "looking_away"),
        ({"face_known": 1, "face_count": 0}, "looking_away"),
        ({"face_known": 0, "face_yaw_abs": 40}, "normal"),
        ({"audio_voiced": 0.6}, "talking"),
        ({"tab_hidden": 1}, "app_switch"),
    ],
)
def test_rules(values, expected):
    result = RuleScorer().predict_proba(np.repeat(row(**values)[None, None], 8, 1))[0]
    assert result.sum() == pytest.approx(1) and CLASSES[result.argmax()] == expected


def test_single_spike_is_gated_but_ungated_alarms():
    risks = [0.05] * 10 + [0.95] + [0.05] * 10
    assert ungated(proba(risks), 0.6) == [(10, 11)]
    assert run(risks) == []


def test_sustained_risk_makes_one_backdated_flag():
    flags = run([0.05] * 10 + [0.95] * 10 + [0.05] * 10)
    assert len(flags) == 1
    assert flags[0].start == 10 and 20 <= flags[0].end <= 24 and flags[0].label == "phone"


@pytest.mark.parametrize("at", [0, 12])
@pytest.mark.parametrize("odd", [{"tab_hidden": 1}, {"face_known": 1, "face_count": 0}])
def test_a_second_of_oddness_is_no_flag_even_at_the_start(at, odd):
    """Early windows repeat the first step, so a dark first webcam image filled a whole window."""
    features = np.repeat(row(face_known=1)[None], 30, 0)
    features[at : at + 2] = row(**odd)
    scores = RuleScorer().predict_proba(feature_windows(features))
    assert gate(scores, features) == []


def test_real_risk_from_the_first_step_is_still_flagged():
    flags = run([0.95] * 12)
    assert len(flags) == 1 and flags[0].end == 12


def test_hysteresis_bridges_a_short_dip():
    risks = [0.95] * 8 + [0.5] * 2 + [0.95] * 8 + [0.0] * 8
    assert len(ungated(proba(risks), 0.6)) == 2
    assert len(run(risks)) == 1


def test_flag_closes_even_with_a_low_threshold():
    engine = RiskEngine(RiskConfig(threshold=0.1))
    for p in proba([0.9] * 8 + [0.0] * 20):
        engine.update(p, NEUTRAL)
    assert len(engine.flags) == 1 and engine.active is None


def test_threshold_change_applies_to_next_steps():
    engine = RiskEngine(RiskConfig(threshold=0.9))
    for p in proba([0.7] * 10):
        assert engine.update(p, NEUTRAL) is None
    engine.set_threshold(0.5)
    assert engine.update(proba([0.7])[0], NEUTRAL) is None  # persistence restarts from old votes
    opened = [engine.update(p, NEUTRAL) for p in proba([0.7] * 5)]
    assert any(opened)


def test_a_broken_score_is_refused_and_leaves_no_trace():
    engine = RiskEngine()
    with pytest.raises(ValueError, match="finite"):
        engine.update(np.full(len(CLASSES), np.nan), NEUTRAL)
    opened = [engine.update(p, NEUTRAL) for p in proba([0.95] * 12)]
    assert any(opened) and np.isfinite(engine.smoothed)


def test_config_validation():
    for bad in ({"threshold": 0}, {"smoothing": 0}, {"persistence": 7, "span": 6}):
        with pytest.raises(ValueError):
            RiskConfig(**bad)


def test_reasons_describe_the_evidence():
    recent = np.array([row(phone_conf=0.8), row(phone_conf=0.5), row()])
    assert explain("phone", recent) == ["phone-like object in 2 of 3 steps (best confidence 0.80)"]
    assert "25 degrees" in explain("looking_away", np.array([row(face_known=1, face_yaw_abs=25)]))[0]
    assert "blocked application" in explain("app_switch", np.array([row(blocked_app=1)]))[0]
    assert "model score only" in explain("talking", np.array([row()]))[0]


def test_flag_metrics_by_hand():
    labels = np.array([0, 0, 1, 1, 0, 0, 0, 2, 2, 0])
    m = flag_metrics([labels], [[(0, 1), (3, 5)]])
    assert (m["flags"], m["false_flags"], m["incidents"], m["incident_recall"]) == (2, 1, 2, 0.5)
    assert m["normal_time_flagged"] == pytest.approx(2 / 6)


def test_baseline_beats_majority_on_unseen_sessions(small_dataset, tmp_path):
    train, test = small_dataset[:11], small_dataset[11:]
    baseline = AggregateBaseline(0).fit(
        np.concatenate([feature_windows(s.features) for s in train]),
        np.concatenate([s.labels for s in train]),
    )
    report = evaluate(baseline, test, thresholds=(0.6,))
    assert report["steps"]["accuracy"] > report["steps"]["majority_accuracy"]
    rows = report["flags"]["0.60"]
    assert rows["full gate"]["false_flags"] <= rows["ungated"]["false_flags"]
    assert "| looking_away |" in report_markdown("baseline", report)

    baseline.save(tmp_path / "b.joblib")
    windows = feature_windows(test[0].features)
    np.testing.assert_allclose(
        load_scorer(tmp_path / "b.joblib").predict_proba(windows), baseline.predict_proba(windows)
    )


def test_probabilities_have_all_columns_when_a_class_was_never_seen():
    windows = np.random.default_rng(0).normal(size=(40, 8, len(FEATURES)))
    scorer = AggregateBaseline(0).fit(windows, np.repeat([0, 3], 20))
    out = scorer.predict_proba(windows)
    assert out.shape == (40, 6) and out[:, [1, 2, 4, 5]].sum() == 0


def test_load_scorer_errors(tmp_path):
    assert load_scorer(None).name == "rules"
    with pytest.raises(FileNotFoundError):
        load_scorer(tmp_path / "missing.joblib")
    (tmp_path / "m.bin").write_bytes(b"")
    with pytest.raises(ValueError):
        load_scorer(tmp_path / "m.bin")
