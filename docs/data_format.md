# Session format

One folder per session, all folders side by side in one root folder:

```
sessions/
  s001/
    meta.json         required
    video.mp4         required (or video.avi), any frame rate
    audio.wav         optional, any sample rate, starts with the video
    screen.mp4        optional (or screen.avi), starts with the video
    events.jsonl      optional
    labels.csv        optional for a demo, needed for training
    detections.jsonl  optional cache of detector output
```

`meta.json`: `{"session_id": "s001", "source": "recorded", "step_seconds": 0.5}`.
Only 0.5 s steps are supported.

`events.jsonl`, one object per line, `t` in seconds from the start. Allowed types:
`tab_hidden`, `tab_visible`, `blur`, `focus`, `paste`, `fullscreen_exit`,
`fullscreen_enter`, `window_change`, `blocked_app`, `app_clear`.

```json
{"t": 12.5, "type": "tab_hidden"}
```

`labels.csv`, with seconds from the start; time not covered is `normal`. Labels:
`phone`, `second_person`, `looking_away`, `talking`, `app_switch`. One label at a time:

```csv
start_s,end_s,label
34.0,41.5,phone
```

`detections.jsonl`, one line per 0.5 s step. When present it replaces YOLO and the
face model:

```json
{"objects": [{"label": "phone", "confidence": 0.81}], "face": {"available": true, "count": 1, "yaw": -4.0, "pitch": 6.0, "pose_known": true}}
```

`ai-guardian synth --out sessions/` writes examples. Train on your own recordings with

```bash
ai-guardian train --data sessions/ --yolo yolov8n.pt --faces
```

Split by person, not by clip: keep all sessions of a test student out of training.
Record only people who agreed to it in writing, store the files encrypted, and agree
on a deletion date. `.gitignore` blocks common media types, `data/` and `instance/`,
but check before you commit.
