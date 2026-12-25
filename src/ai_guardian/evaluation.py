"""Step-level metrics and flag-level comparison of gated and ungated alerts."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from . import CLASSES, STEP_SECONDS
from .fusion.model import predict_session
from .fusion.risk import RiskConfig, gate, ungated
from .sessions import SessionData, label_runs


def step_metrics(labels: np.ndarray, predicted: np.ndarray) -> dict:
    ids = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predicted, labels=ids, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(recall[support > 0].mean()),
        "macro_f1": float(f1_score(labels, predicted, labels=ids, average="macro", zero_division=0)),
        "majority_accuracy": float(np.bincount(labels).max() / len(labels)),
        "per_class": {
            name: {"precision": float(p), "recall": float(r), "f1": float(f), "steps": int(s)}
            for name, p, r, f, s in zip(CLASSES, precision, recall, f1, support)
        },
        "confusion": confusion_matrix(labels, predicted, labels=ids).tolist(),
    }


def flag_metrics(all_labels: list[np.ndarray], all_flags: list[list[tuple[int, int]]]) -> dict:
    """Count flags that touch no incident, incidents found, and time to first flag.

    ``all_flags`` holds (start, end) steps per session, half-open.
    """
    false = total = incidents = found = 0
    flagged_normal = normal = 0
    for labels, flags in zip(all_labels, all_flags):
        mask = np.zeros(len(labels), bool)
        for start, end in flags:
            total += 1
            false += not (labels[start:end] > 0).any()
            mask[start:end] = True
        for start, end in label_runs(labels > 0):
            if labels[start]:
                incidents += 1
                found += bool(mask[start:end].any())
        normal += int((labels == 0).sum())
        flagged_normal += int((mask & (labels == 0)).sum())
    hours = sum(len(x) for x in all_labels) * STEP_SECONDS / 3600
    return {
        "flags": total,
        "false_flags": false,
        "false_flags_per_hour": false / hours,
        "flag_precision": (total - false) / total if total else float("nan"),
        "incidents": incidents,
        "incident_recall": found / incidents if incidents else float("nan"),
        "normal_time_flagged": flagged_normal / max(normal, 1),
    }


def evaluate(scorer, sessions: list[SessionData], thresholds=(0.5, 0.6, 0.7, 0.8)) -> dict:
    """Full report for one scorer on held-out sessions."""
    probabilities = [predict_session(scorer, s) for s in sessions]
    labels = [s.labels for s in sessions]
    report = {
        "steps": step_metrics(
            np.concatenate(labels), np.concatenate(probabilities).argmax(1)
        ),
        "flags": {},
    }
    for threshold in thresholds:
        config = RiskConfig(threshold=threshold)
        variants = {
            "ungated": config,
            "smoothing only": RiskConfig(threshold, 0.0, config.smoothing, 1, 1),
            "persistence only": RiskConfig(threshold, 0.0, 1.0, config.persistence, config.span),
            "full gate": config,
        }
        rows = {}
        for name, variant in variants.items():
            if name == "ungated":
                flags = [ungated(p, threshold) for p in probabilities]
            else:
                flags = [
                    [(f.start, f.end) for f in gate(p, s.features, variant)]
                    for p, s in zip(probabilities, sessions)
                ]
            rows[name] = flag_metrics(labels, flags)
        report["flags"][f"{threshold:.2f}"] = rows
    return report


def report_markdown(name: str, report: dict) -> str:
    """Render one scorer's report as Markdown tables."""
    steps = report["steps"]
    lines = [
        f"### {name}", "",
        f"Step accuracy {steps['accuracy']:.3f} (always answering the most common class: "
        f"{steps['majority_accuracy']:.3f}), balanced accuracy {steps['balanced_accuracy']:.3f}, "
        f"macro F1 {steps['macro_f1']:.3f}.", "",
        "| class | precision | recall | F1 | steps |", "|---|---|---|---|---|",
    ]
    for label, m in steps["per_class"].items():
        lines.append(
            f"| {label} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['steps']} |"
        )
    lines += [
        "", "| threshold | alerting | flags | false flags | false/hour | flag precision "
        "| incidents found | normal time flagged |", "|---|---|---|---|---|---|---|---|",
    ]
    for threshold, rows in report["flags"].items():
        for variant, m in rows.items():
            lines.append(
                f"| {threshold} | {variant} | {m['flags']} | {m['false_flags']} "
                f"| {m['false_flags_per_hour']:.1f} | {m['flag_precision']:.3f} "
                f"| {m['incident_recall']:.3f} of {m['incidents']} | {m['normal_time_flagged']:.1%} |"
            )
    return "\n".join(lines) + "\n"
