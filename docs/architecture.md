# Architecture

```mermaid
flowchart LR
  subgraph Student
    B[Browser page<br/>camera, mic, optional screen,<br/>tab, paste, full screen events]
    A[Optional desktop agent<br/>process and window blocklist]
  end
  subgraph Pipeline["FeatureExtractor, one 32-value row per 0.5 s"]
    M[KRCDS motion]
    S[DBS-KM segmentation]
    Y[YOLO objects]
    F[Face count and head pose]
    V[Audio features and VAD]
    C[Screen change]
    E[App and browser state]
  end
  B --> M & S & Y & F & V & C & E
  A --> E
  M & S & Y & F & V & C & E --> W[Window of 8 steps]
  B -- 48x64 frames --> N
  W --> R[Rules] & K[Random forest baseline] & N[CNN-LSTM]
  R & K & N -- one chosen scorer --> G[Risk engine<br/>smoothing, persistence, hysteresis]
  G --> D[(SQLite<br/>scores, events, flags)]
  D --> P[Proctor page<br/>human review]
```

## Signals

| Module | Method | Output |
|---|---|---|
| `motion/krcds.py` | Large then small diamond search. Candidates are ranked by Kendall's tau-b on 25 smoothed pixels per block, blended with SAD on flat blocks; blocks with no motion stop at once. | speed, moving share, coherence, mean tau |
| `segmentation/dbs_kmeans.py` | K-Means on CIELAB colour and position; k has the lowest Davies-Bouldin score. | number of regions, entropy of their sizes |
| `vision/objects.py` | Ultralytics YOLO, COCO classes person, laptop, phone, book. | best confidence per object, second-best person |
| `vision/faces.py` | MediaPipe Face Landmarker, else YuNet, else Haar, else "unknown". | face count, yaw, pitch |
| `audio/features.py` | RMS, zero crossings, spectral centroid and flatness, MFCC, adaptive energy and spectral VAD. | chunk means, voiced share |
| `screen/capture.py` | Difference from the previous screen image. | changed share, window switch |
| `screen/monitor.py` | Processes and active window title against a YAML blocklist. | events |

The paper names KRCDS and DBS-KM; the details above are **our formulation** of those
ideas, not a transcription of the paper's algorithms.

A signal that is missing (no face model, no microphone, no screen sharing) gets a neutral
value. `face_known = 0` tells the scorers that faces are unknown rather than absent. There
is no such column for sound: silence and a missing microphone look the same. The rules then
see no speech and nothing else changes. A trained model may become less sensitive when it
has only seen sessions with sound: with the sound removed from 12 synthetic sessions, the
random forest raised 5 flags instead of 26. The proctor therefore sees "no microphone" when
there is none or it stops during the exam, and "no sound" when the browser cannot record it.

The desktop agent runs on the student's computer, under the student's control. Its silence
says nothing about which apps are open.

## Model inputs

- `frames`: (batch, 8, 48, 64, 3), BGR, 0 to 255
- `features`: (batch, 8, 32), columns listed in `pipeline.FEATURES`
- output: softmax over normal, phone, second_person, looking_away, talking, app_switch

The CNN runs on each frame (`TimeDistributed`); its 32-value embedding is joined with
that step's features and an LSTM with 48 units reads the 8 steps. Windows look only
backwards, so the same model works live. The baseline gets the mean, spread, minimum,
maximum and last value of each feature, and no images.

## From scores to flags

Risk is `1 - P(normal)`. For the first 7 steps it is scaled by the real share of the
window, which is still padded with copies of step one. This keeps one odd first image from
raising a flag, but finds fewer incidents that are already under way at the start
([measured](results.md#what-the-start-up-rule-costs)). `fusion/risk.py` then applies:

1. **Smoothing:** an exponential moving average (newest step weighs 0.45).
2. **Persistence:** at least 4 of the last 6 steps must be over the threshold.
3. **Hysteresis:** an open flag closes only 0.2 below the threshold (or at half of it,
   if that is higher).

The live server starts this evidence afresh after 30 s without a sample, so that a flag
never spans a network outage. Each such pause is listed among the session's events
("no samples for 45 s").

Each flag carries reasons built from the raw features, such as "phone-like object in
5 of 6 steps (best confidence 0.81)", so that a proctor can check the claim.

## Time not seen

Somebody could pause the camera on purpose to do something unseen. The server therefore
remembers when each student was last seen, which means the last **new** camera picture. A
sample without a picture does not count, and neither does one with exactly the same picture
as before. A stopped camera repeats its last picture for ever; a live one has noise, so its
pictures differ, except when they are almost black.

Every gap of more than 5 s is stored, and the proctor's session list shows the total, such as
"not seen 590 s in 20 pauses". A student who ends the session and checks in again within 6
hours does not start from zero: the time in between counts too. The server does not know when
an exam ends, so a break between two exams on one day also counts.

This total is never a flag and never changes a score, because honest reasons look the same: a
weak connection (a slow line needs up to 20 s for one sample), a busy server, a dark room or a
covered camera.

If samples keep coming for 30 s without a new picture, the session's events also list
"camera still", once each time, and the student page says "Your camera sends no new
picture". It is not scored either, and pauses between samples do not add up to it.

The student page checks the camera before every sample. When the camera has stopped, for
example because it was unplugged, the page stops too, says so, and shows the check-in form to
start again. When a shared screen or the microphone stops, it says so and goes on without it.

## Server

Flask and SQLite. Media is decoded in memory, reduced to features and dropped; the
last eight 48x64 thumbnails per session stay in memory for the CNN. Analysis state is
per process, so run **one** process with several threads, for example
`waitress-serve --inbuf-overflow=2097152 --call ai_guardian.server:create_app`. The first
option keeps uploads in memory; Waitress otherwise buffers bodies over 512 KB in a
temporary file. A session has at most one sample in analysis; a second one gets a 429.
All events are scored, but at most 300 a minute are stored per session; the proctor sees an
"event flood" entry when some were left out. The proctor's page shows the latest 50 events
of each type, so that many focus changes cannot push out a paste, and gives the totals of the
types that have more.

Events come from the student's computer, so they carry no free text, with one exception:
`blocked_app` names the app. The desktop agent sends only names from its blocklist, but a
script that has the session token can put any text of up to 80 characters there. Read it as a
claim from the student's computer. The exam page's own route refuses the agent's types. A
session keeps a copy of the student's name from check-in; editing the roster later does not
rename old evidence. A database from an older version gets the missing tables and column when
it is opened.

| Route | Who | Purpose |
|---|---|---|
| `POST /verify_student` | student | roster check, consent, session token |
| `POST /api/sessions/<id>/sample` | session token | one step: JPEG frame, PCM audio, optional screen, browser events |
| `GET, POST /api/sessions/<id>/events` | session token | own event log; desktop agent events |
| `POST /api/sessions/<id>/end` | session token | finish |
| `GET /detections` | proctor | latest flags |
| `POST /set_threshold` | proctor | change the threshold, also for running sessions |
| `GET /api/proctor/overview`, `GET, DELETE /api/proctor/sessions/<id>` | proctor | live view, deletion |
| `POST /api/proctor/students`, `POST /api/proctor/flags/<id>/review` | proctor | roster, review decision |

Security choices: the proctor token (`ai-guardian token`), student codes and session tokens
are random, never chosen by a person, stored only as hashes and compared in constant time.
A session token stops working when the session ends, or after 6 hours without a sample,
because closing the tab does not end a session. All of them have 64 random bits or more, so
guessing is hopeless without a limit on attempts, and there is none: it would only let
somebody lock the proctor or an exam room out. The server does not start without a proctor
token. Image dimensions are checked before decoding; bearer headers instead of cookies rule out CSRF; a strict content security
policy allows no inline script.
