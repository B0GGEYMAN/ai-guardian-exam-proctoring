# Results

Everything on this page was measured on **synthetic data** made by
`ai_guardian/synthetic.py` (cartoon scenes, artificial sound). In that data the
YOLO and face-model outputs are simulated from the ground truth with misses and
false alarms. The numbers show that the pipeline works and how its parts compare.
They are not estimates of accuracy in real exams, and they do not reproduce the
figures reported in the paper.

Environment: Python 3.13.18, NumPy 2.5.3, scikit-learn 1.9.1, OpenCV 5.0.0, 2 CPU
cores, no GPU. Run on 25 December 2026. Other library versions may shift the
random forest results slightly.

The CNN-LSTM row further down comes from the GitHub Actions job `cnn-lstm` instead (Python
3.12, `tensorflow-cpu`), because TensorFlow was not available on that machine.

## Commands

Training and test sessions come from different seeds, and nothing was tuned on
the test sessions. Shown for repeat 0; repeats 1 and 2 use seeds 1/1001 and 2/1002.

```bash
ai-guardian train --seed 0 --out models/baseline.joblib                     # 60 sessions
ai-guardian train --seed 0 --no-detectors --out models/no_detectors.joblib  # ablation
ai-guardian evaluate rules models/baseline.joblib models/no_detectors.joblib --seed 1000  # 30 sessions
ai-guardian benchmark --seed 0
```

Each session has 120 steps of 0.5 s, so the test set is 30 minutes in total.

## CNN-LSTM, one run

Same synthetic split as repeat 0 (60 training sessions from seed 0, 30 test sessions from
seed 1000). Training stopped early after 8 epochs, about 60 s.

```bash
ai-guardian train --model cnn_lstm --sessions 60 --seed 0 --epochs 15
ai-guardian evaluate models/cnn_lstm.keras --sessions 30 --seed 1000
```

| scorer | step accuracy | macro F1 | false flags, ungated / full gate | incidents found, ungated / full gate |
|---|---|---|---|---|
| random forest baseline | 0.868 | 0.780 | 34 / 2 | 0.901 / 0.775 |
| CNN-LSTM | 0.893 | 0.830 | 64 / 10 | 1.000 / 0.986 |

Threshold 0.60. The CNN-LSTM misses far fewer incidents but raises more false flags. Its weakest
class is also `looking_away` (F1 0.678). This is a single run, so small differences are not
meaningful, and the frames are cartoon scenes, which are much easier than real video. The CNN-LSTM
row was measured before the risk of a session's first 7 steps was scaled down, so its full-gate
numbers may differ slightly today.

## Three repeats, threshold 0.60

| scorer | metric | repeat 0 | repeat 1 | repeat 2 |
|---|---|---|---|---|
| always "normal" | step accuracy | 0.719 | 0.676 | 0.719 |
| rules | step accuracy | 0.817 | 0.811 | 0.815 |
| rules | macro F1 | 0.691 | 0.732 | 0.681 |
| baseline | step accuracy | 0.868 | 0.888 | 0.891 |
| baseline | macro F1 | 0.780 | 0.829 | 0.822 |

Baseline, every run of steps over the threshold (ungated) against the full gate:

| metric | alerting | repeat 0 | repeat 1 | repeat 2 |
|---|---|---|---|---|
| false flags | ungated | 34 | 27 | 42 |
| false flags | full gate | 2 | 0 | 1 |
| incidents found | ungated | 0.901 | 0.918 | 1.000 |
| incidents found | full gate | 0.775 | 0.836 | 0.912 |
| normal time flagged | ungated | 3.9% | 3.5% | 4.8% |
| normal time flagged | full gate | 9.3% | 8.4% | 10.0% |

How to read this:

- Gating removes nearly all false flags from the baseline, but it **also misses
  more incidents** (8 to 13 percentage points at the same threshold).
- At similar recall the gate still helps. In repeat 0, the gate at 0.50 finds 0.845
  of incidents with 7 false flags; ungated alerts at 0.70 find 0.803 with 17.
- Hysteresis keeps flags open longer, so more normal time next to real incidents
  falls inside a flag. A false flag here means one that touches no incident at all;
  the "normal time flagged" column shows this side of the trade.
- For the rules, whose scores are already window averages, the gate changes little
  (9 to 6, 12 to 8 and 14 to 8 false flags).
- `looking_away` is the weakest class (F1 0.56 in repeat 0). It rests almost entirely
  on noisy head pose, and short glances are deliberately labelled normal.
- Without the simulated detector columns, macro F1 falls from 0.780 to 0.618, so the
  headline depends heavily on how good the real detectors are.

## What the start-up rule costs

In a session's first 7 steps the window is padded with copies of the first step, so the gate
scales the risk down by the real share of the window. That removes false flags at the start,
but it also hides real incidents there. The tables on this page **cannot show that cost**:
no synthetic incident begins before step 9. They only show the benefit, one false flag less in
five of the rules' rows in repeat 0. The "ungated" rows do not use the scaling, so the gate gets
the credit for it.

To measure the cost, each test session of repeat 0 was cut so that it begins exactly at an
incident, once for each of the 71 incidents (threshold 0.60, full gate):

| incidents found when the session begins with one | without the scaling | with it (current) |
|---|---|---|
| rules | 0.972 | 0.915 |
| random forest baseline | 0.775 | 0.676 |

A risk of 1.0 from the first step on is flagged at step 8 (4 s) instead of step 4 (2 s), and the
flag begins 2 s into the session instead of at its start. The live server applies the same rule
again after every pause of more than 30 s. The CNN-LSTM was not measured.

<details><summary>Code</summary>

```python
from ai_guardian.fusion import risk
from ai_guardian.fusion.model import predict_session
from ai_guardian.fusion.scorers import load_scorer
from ai_guardian.sessions import SessionData, label_runs
from ai_guardian.synthetic import synthetic_dataset

cuts = [
    SessionData("cut", s.features[start:], s.frames[start:], s.labels[start:])
    for s in synthetic_dataset(30, seed=1000)
    for start, _ in label_runs(s.labels > 0) if s.labels[start]
]
for model in (None, "models/baseline.joblib"):
    scorer = load_scorer(model)
    for risk.WINDOW in (1, 8):  # 1 switches the scaling off
        found = 0
        for cut in cuts:
            _, end = label_runs(cut.labels > 0)[0]
            flags = risk.gate(predict_session(scorer, cut), cut.features)
            found += any(flag.start < end for flag in flags)
        print(scorer.name, risk.WINDOW, f"{found / len(cuts):.3f} of {len(cuts)}")
```

</details>

## Full tables, repeat 0

### Rules (no training)

Step accuracy 0.817 (always answering the most common class: 0.719), balanced accuracy 0.676, macro F1 0.691.

| class | precision | recall | F1 | steps |
|---|---|---|---|---|
| normal | 0.870 | 0.878 | 0.874 | 2588 |
| phone | 0.802 | 0.455 | 0.580 | 187 |
| second_person | 0.709 | 0.582 | 0.639 | 134 |
| looking_away | 0.744 | 0.497 | 0.596 | 199 |
| talking | 0.716 | 0.797 | 0.754 | 187 |
| app_switch | 0.598 | 0.849 | 0.702 | 305 |

| threshold | alerting | flags | false flags | false/hour | flag precision | incidents found | normal time flagged |
|---|---|---|---|---|---|---|---|
| 0.50 | ungated | 86 | 13 | 26.0 | 0.849 | 0.972 of 71 | 12.4% |
| 0.50 | smoothing only | 78 | 10 | 20.0 | 0.872 | 0.958 of 71 | 14.3% |
| 0.50 | persistence only | 77 | 9 | 18.0 | 0.883 | 0.930 of 71 | 12.0% |
| 0.50 | full gate | 74 | 9 | 18.0 | 0.878 | 0.944 of 71 | 18.6% |
| 0.60 | ungated | 88 | 9 | 18.0 | 0.898 | 0.958 of 71 | 9.4% |
| 0.60 | smoothing only | 75 | 7 | 14.0 | 0.907 | 0.901 of 71 | 11.1% |
| 0.60 | persistence only | 75 | 6 | 12.0 | 0.920 | 0.901 of 71 | 9.1% |
| 0.60 | full gate | 69 | 6 | 12.0 | 0.913 | 0.901 of 71 | 14.7% |
| 0.70 | ungated | 79 | 7 | 14.0 | 0.911 | 0.887 of 71 | 8.3% |
| 0.70 | smoothing only | 66 | 7 | 14.0 | 0.894 | 0.817 of 71 | 9.5% |
| 0.70 | persistence only | 63 | 6 | 12.0 | 0.905 | 0.803 of 71 | 8.2% |
| 0.70 | full gate | 62 | 5 | 10.0 | 0.919 | 0.817 of 71 | 12.8% |
| 0.80 | ungated | 69 | 6 | 12.0 | 0.913 | 0.803 of 71 | 7.2% |
| 0.80 | smoothing only | 57 | 4 | 8.0 | 0.930 | 0.732 of 71 | 7.5% |
| 0.80 | persistence only | 55 | 5 | 10.0 | 0.909 | 0.690 of 71 | 7.1% |
| 0.80 | full gate | 51 | 2 | 4.0 | 0.961 | 0.690 of 71 | 9.6% |

### Baseline (random forest)

Step accuracy 0.868 (always answering the most common class: 0.719), balanced accuracy 0.758, macro F1 0.780.

| class | precision | recall | F1 | steps |
|---|---|---|---|---|
| normal | 0.886 | 0.937 | 0.911 | 2588 |
| phone | 0.817 | 0.813 | 0.815 | 187 |
| second_person | 0.832 | 0.888 | 0.859 | 134 |
| looking_away | 0.618 | 0.513 | 0.560 | 199 |
| talking | 0.849 | 0.845 | 0.847 | 187 |
| app_switch | 0.913 | 0.551 | 0.687 | 305 |

| threshold | alerting | flags | false flags | false/hour | flag precision | incidents found | normal time flagged |
|---|---|---|---|---|---|---|---|
| 0.50 | ungated | 162 | 53 | 106.0 | 0.673 | 0.958 of 71 | 6.6% |
| 0.50 | smoothing only | 90 | 16 | 32.0 | 0.822 | 0.930 of 71 | 7.9% |
| 0.50 | persistence only | 100 | 23 | 46.0 | 0.770 | 0.831 of 71 | 6.1% |
| 0.50 | full gate | 65 | 7 | 14.0 | 0.892 | 0.845 of 71 | 13.9% |
| 0.60 | ungated | 141 | 34 | 68.0 | 0.759 | 0.901 of 71 | 3.9% |
| 0.60 | smoothing only | 82 | 4 | 8.0 | 0.951 | 0.831 of 71 | 4.6% |
| 0.60 | persistence only | 81 | 10 | 20.0 | 0.877 | 0.761 of 71 | 3.1% |
| 0.60 | full gate | 57 | 2 | 4.0 | 0.965 | 0.775 of 71 | 9.3% |
| 0.70 | ungated | 133 | 17 | 34.0 | 0.872 | 0.803 of 71 | 1.9% |
| 0.70 | smoothing only | 72 | 6 | 12.0 | 0.917 | 0.690 of 71 | 2.0% |
| 0.70 | persistence only | 72 | 6 | 12.0 | 0.917 | 0.592 of 71 | 1.5% |
| 0.70 | full gate | 46 | 2 | 4.0 | 0.957 | 0.592 of 71 | 5.3% |
| 0.80 | ungated | 115 | 9 | 18.0 | 0.922 | 0.690 of 71 | 0.8% |
| 0.80 | smoothing only | 52 | 5 | 10.0 | 0.904 | 0.521 of 71 | 0.7% |
| 0.80 | persistence only | 57 | 2 | 4.0 | 0.965 | 0.465 of 71 | 0.4% |
| 0.80 | full gate | 33 | 0 | 0.0 | 1.000 | 0.465 of 71 | 2.4% |

### Ablation: baseline without the simulated YOLO and face columns

Step accuracy 0.831 (always answering the most common class: 0.719), balanced accuracy 0.600, macro F1 0.618.

| class | precision | recall | F1 | steps |
|---|---|---|---|---|
| normal | 0.848 | 0.959 | 0.900 | 2588 |
| phone | 0.473 | 0.374 | 0.418 | 187 |
| second_person | 0.780 | 0.873 | 0.824 | 134 |
| looking_away | 0.818 | 0.045 | 0.086 | 199 |
| talking | 0.818 | 0.840 | 0.828 | 187 |
| app_switch | 0.902 | 0.511 | 0.653 | 305 |

| threshold | alerting | flags | false flags | false/hour | flag precision | incidents found | normal time flagged |
|---|---|---|---|---|---|---|---|
| 0.50 | ungated | 139 | 43 | 86.0 | 0.691 | 0.958 of 71 | 5.8% |
| 0.50 | smoothing only | 79 | 12 | 24.0 | 0.848 | 0.859 of 71 | 6.0% |
| 0.50 | persistence only | 84 | 13 | 26.0 | 0.845 | 0.775 of 71 | 4.5% |
| 0.50 | full gate | 58 | 3 | 6.0 | 0.948 | 0.789 of 71 | 10.6% |
| 0.60 | ungated | 124 | 26 | 52.0 | 0.790 | 0.859 of 71 | 3.1% |
| 0.60 | smoothing only | 70 | 5 | 10.0 | 0.929 | 0.704 of 71 | 3.5% |
| 0.60 | persistence only | 69 | 5 | 10.0 | 0.928 | 0.662 of 71 | 2.2% |
| 0.60 | full gate | 49 | 1 | 2.0 | 0.980 | 0.662 of 71 | 6.5% |
| 0.70 | ungated | 93 | 15 | 30.0 | 0.839 | 0.620 of 71 | 1.5% |
| 0.70 | smoothing only | 51 | 5 | 10.0 | 0.902 | 0.479 of 71 | 1.7% |
| 0.70 | persistence only | 55 | 3 | 6.0 | 0.945 | 0.493 of 71 | 1.1% |
| 0.70 | full gate | 35 | 1 | 2.0 | 0.971 | 0.465 of 71 | 4.0% |
| 0.80 | ungated | 69 | 6 | 12.0 | 0.913 | 0.437 of 71 | 0.8% |
| 0.80 | smoothing only | 38 | 3 | 6.0 | 0.921 | 0.366 of 71 | 0.9% |
| 0.80 | persistence only | 44 | 0 | 0.0 | 1.000 | 0.380 of 71 | 0.5% |
| 0.80 | full gate | 27 | 0 | 0.0 | 1.000 | 0.380 of 71 | 2.6% |

## Motion search: KRCDS against full-search SAD

A textured 128x128 patch moves by a known offset over a textured background,
320x240 pixels, 16 px blocks. Both methods use the same search range. "Still"
blocks include those uncovered by the moving patch, which have no correct match.
Timings are medians on this machine and vary between runs.

Displacements up to 7 px, 30 pairs, seed 0

| condition | method | moving blocks within 1 px | still blocks within 1 px | PSNR (dB) | candidates / block | ms / 320x240 frame |
|---|---|---|---|---|---|---|
| clean | KRCDS | 96.1% | 97.7% | 39.6 | 10.8 | 8.4 |
| clean | full search SAD | 100.0% | 97.9% | 41.4 | 201.2 | 37.9 |
| noise (sd 4) | KRCDS | 91.0% | 96.9% | 31.6 | 18.7 | 15.7 |
| noise (sd 4) | full search SAD | 98.7% | 96.2% | 32.2 | 201.2 | 38.1 |
| exposure x1.25 +12 | KRCDS | 89.2% | 97.4% | 16.3 | 11.2 | 14.0 |
| exposure x1.25 +12 | full search SAD | 3.9% | 2.0% | 18.4 | 201.2 | 40.6 |
| exposure x1.25 +12, noise | KRCDS | 82.1% | 96.5% | 16.2 | 18.5 | 14.0 |
| exposure x1.25 +12, noise | full search SAD | 3.8% | 2.1% | 18.3 | 201.2 | 33.9 |

Displacements up to 15 px, 30 pairs, seed 0

| condition | method | moving blocks within 1 px | still blocks within 1 px | PSNR (dB) | candidates / block | ms / 320x240 frame |
|---|---|---|---|---|---|---|
| clean | KRCDS | 83.3% | 96.2% | 33.0 | 17.5 | 13.2 |
| clean | full search SAD | 100.0% | 96.0% | 37.6 | 855.5 | 174.4 |
| noise (sd 4) | KRCDS | 73.2% | 95.5% | 29.0 | 25.5 | 22.1 |
| noise (sd 4) | full search SAD | 98.3% | 94.6% | 31.7 | 855.5 | 169.5 |
| exposure x1.25 +12 | KRCDS | 69.0% | 96.0% | 16.1 | 17.4 | 13.7 |
| exposure x1.25 +12 | full search SAD | 2.1% | 1.5% | 19.0 | 855.5 | 171.2 |
| exposure x1.25 +12, noise | KRCDS | 58.5% | 95.1% | 16.1 | 24.8 | 20.9 |
| exposure x1.25 +12, noise | full search SAD | 1.8% | 1.6% | 18.9 | 855.5 | 168.2 |

How to read this:

- KRCDS tests about 11 to 25 candidates per block instead of 201 or 856.
- Without exposure change, full search is more accurate, clearly so for large
  displacements: a diamond search can stop in a local optimum.
- When exposure changes between frames, SAD matching breaks down and rank
  correlation mostly keeps working. That is the case for using Kendall's tau.
- PSNR in the exposure rows is dominated by the brightness change itself (blocks are
  copied without correcting it), so it does not measure motion accuracy there.
