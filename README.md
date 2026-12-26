# AI Guardian: Online Exam Proctoring System

AI Guardian watches several signals during an online exam (camera, sound, screen and
browser or app activity), combines them over time, and points a human proctor to the
moments worth a look. Each flag comes with its reasons. It never decides that someone
cheated.

It accompanies the paper
[AI Guardian: A Hybrid CNN-LSTM Model for Enhancing Exam Security with YOLO Powered Cheating Detection](https://link.springer.com/chapter/10.1007/978-3-032-19239-4_30).

> **About the numbers.** The paper reports 98.2% accuracy and 37% fewer false
> positives. This repository is a clean reimplementation and does **not** reproduce
> those figures. The results in [docs/results.md](docs/results.md) come from synthetic
> data and say nothing about accuracy in real exams.

## What is inside

- **Motion:** Kendall Rank Correlated Diamond Search (KRCDS)
- **Segmentation:** K-Means with k chosen by the Davies-Bouldin score (DBS-KM)
- **Vision:** YOLO for phones, books, laptops and people; face count and head pose
- **Audio:** spectral features, MFCC and voice activity detection
- **Screen and apps:** window switches, tab focus, paste, full screen, app blocklist
- **Fusion:** a Keras CNN-LSTM, a random forest baseline, and transparent rules
- **Risk engine:** smoothing, persistence and hysteresis to cut false alarms
- **Web app:** a student page with consent notice and a live proctor dashboard

KRCDS and DBS-KM follow the ideas named in the paper. The exact formulas, layer sizes and
thresholds here are this repository's own and may differ from the published experiments.

## Quick start

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
pytest

ai-guardian demo                          # flags in one synthetic session
ai-guardian train                         # baseline -> models/baseline.joblib
ai-guardian evaluate rules models/baseline.joblib
ai-guardian benchmark                     # KRCDS vs full search
```

Run the web app:

```bash
ai-guardian token                         # prints the proctor token once
ai-guardian serve
```

Open <http://127.0.0.1:5000/proctor> with that token, add a student, and note the access
code. The student checks in at <http://127.0.0.1:5000/>; capitals, spaces and hyphens in
the code do not matter, and a laptop without a microphone will do. Only a hash of the token is kept.
If you lose it, run `ai-guardian token` again: the new token replaces the old one at once.
Run both commands in the same folder, or set `AI_GUARDIAN_DB`; the first one prints the full
path of its database.

### Real video

```bash
pip install -e ".[vision]"
ai-guardian demo exam.mp4 --audio exam.wav --yolo yolov8n.pt --faces --annotated out.mp4
```

YOLO downloads its weights on first use. For faces, put one of these files in place:

- `models/face_landmarker.task` from the
  [MediaPipe Face Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- `models/yunet.onnx` from the
  [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

Without them, OpenCV 4 falls back to a Haar cascade (face count only). OpenCV 5 no
longer ships it, so face signals are then switched off, and the dashboard says so.

### CNN-LSTM

```bash
pip install -e ".[deep]"
ai-guardian train --model cnn_lstm        # -> models/cnn_lstm.keras
ai-guardian evaluate models/cnn_lstm.keras
```

### Server settings

| Variable | Default | Meaning |
|---|---|---|
| `AI_GUARDIAN_YOLO` | off | YOLO weights, e.g. `yolov8n.pt` |
| `AI_GUARDIAN_MODEL` | rules | `.joblib` or `.keras` file; load only models you trained yourself |
| `AI_GUARDIAN_RETENTION_DAYS` | 30 | older records are deleted while the server is in use |
| `AI_GUARDIAN_DB` | `instance/guardian.db` | SQLite file |

A model file can run any program when it is loaded, so never use one from somebody else. The
same goes for YOLO weights (`.pt`): take them only from Ultralytics or from your own training.

A model trained on synthetic data is not fit for real sessions; keep the default rules
until you have trained on suitable recordings.

### Desktop agent (optional)

A student can also run `ai-guardian agent` during the exam. It reports when an app on the
[blocklist](src/ai_guardian/data/blocklist.yml) is open and when the active window changes,
without its title. The exam page has a closed "Desktop agent" section that copies the
command, and separately the session token, which the agent asks for. The page never shows
the token.

Starting it takes the student out of the exam page, first to run the command and then to paste
the token. That is logged, and after 4 to 8 seconds the default rules raise a flag. If your exam uses
the agent, expect these events at the start and dismiss the flag.

**A silent agent proves nothing.** It may not be running, the app may have been renamed, or
the student may have changed the program. Treat its reports as a hint and its silence as no
information.

## Results in short

Synthetic test sessions, three repeats, threshold 0.60:

| | step accuracy | macro F1 |
|---|---|---|
| always "normal" | 0.68 to 0.72 | |
| rules | 0.81 to 0.82 | 0.68 to 0.73 |
| random forest baseline | 0.87 to 0.89 | 0.78 to 0.83 |
| CNN-LSTM (one run, in CI) | 0.89 | 0.83 |

For the baseline, gating cut false flags from 34, 27 and 42 to 2, 0 and 1 per 30
minutes of footage, but found 8 to 13 percentage points fewer incidents.
Tables, trade-offs and commands: [docs/results.md](docs/results.md).

## Layout

```
src/ai_guardian/
  motion/  segmentation/  vision/  audio/  screen/    one package per signal
  pipeline.py      raw observation -> feature row
  sessions.py      on-disk format and loader
  synthetic.py     synthetic session generator
  fusion/          windows, scorers, CNN-LSTM, risk engine
  evaluation.py  benchmark.py  demo.py  agent.py  cli.py
  server/          Flask app, SQLite store, web pages
tests/
docs/              architecture, data format, results
```

More detail: [architecture](docs/architecture.md), [data format](docs/data_format.md).

## Limits

- Not validated on real exams or real people. Thresholds and rules are starting points.
- Head pose is a weak hint. Reading, thinking, tics or a second monitor can look like
  "looking away". Lighting and skin tone can affect detectors; test for bias first.
- The voice detector hears speech-like sound, not who speaks. A television can trigger it.
- The browser cannot see other devices or programs, and a determined user can bypass
  client-side checks.
- **Forged video cannot be detected.** A virtual camera can play a recording of a calm
  student. The server notices only a picture that is missing or never changes.
- "Not seen" time is no proof of anything. A weak connection, a busy server, a dark room or a
  covered camera looks the same as a stopped one. Time between two check-ins within 6 hours
  counts too, so a break between two exams on one day shows up as one long pause.
- Verification uses roster details and an access code, not face recognition.
- For anything beyond your own machine, use HTTPS (browsers require it for the camera)
  and a production WSGI server; see the [architecture notes](docs/architecture.md#server).

## Privacy and fair use

- Monitoring starts only after consent. During the exam, students see the browser events
  that the page logs. They do **not** see their risk score, their flags, how long they were
  not seen, or what the desktop agent reports. Only the proctor sees those, so tell students
  about them and show them on request.
- Images and sound are analysed in memory and never written to disk by the server.
- Stored: roster details, scores, events, flags and the times without a new picture. They are deleted after the retention
  period, and a proctor can delete a session at any time.
- A flag is a request for human review, never an automatic penalty. Give students a way
  to respond, and offer an alternative to those who cannot or will not be monitored.
- Check the law and your institution's rules before use.

How to report a security problem, and what the server cannot protect against:
[SECURITY.md](SECURITY.md).

## Citation

> AI Guardian: A Hybrid CNN-LSTM Model for Enhancing Exam Security with YOLO Powered
> Cheating Detection. ICSD 2025, Springer, pp. 363-371.
> <https://link.springer.com/chapter/10.1007/978-3-032-19239-4_30>

## License

[MIT](LICENSE)
