import io
import json
import logging
import os
import sqlite3
import struct
import tempfile
import threading
import time
import urllib.error

import cv2
import numpy as np
import pytest
from werkzeug.serving import make_server

from ai_guardian import agent as agent_module
from ai_guardian.agent import post_events, run_agent
from ai_guardian.server import Settings, create_app
from ai_guardian.server import app as app_module
from ai_guardian.server import live as live_module
from ai_guardian.server import store as store_module
from ai_guardian.server.live import decode_jpeg, jpeg_size
from ai_guardian.server.store import Store, digest
from ai_guardian.vision import Detection, FaceState

TOKEN = "test-proctor-token-0123456789"
PROCTOR = {"Authorization": f"Bearer {TOKEN}"}
STUDENT = {"student_id": "S-1", "student_name": "Test Student", "student_email": "s1@example.edu"}
RNG = np.random.default_rng(0)


class FakeDetector:
    def __init__(self):
        self.found = []

    def detect(self, frame):
        return self.found


class FakeFaces:
    backend = "fake"

    def analyse(self, frame):
        return FaceState(available=True, count=1, pose_known=True)


@pytest.fixture
def detector():
    return FakeDetector()


@pytest.fixture
def app(tmp_path, detector, monkeypatch):
    monkeypatch.setattr(live_module, "MIN_INTERVAL", 0.0)
    path = str(tmp_path / "t.db")
    with Store(path)._db() as db:
        db.execute("INSERT INTO settings VALUES ('proctor_token', ?)", (digest(TOKEN),))
    return create_app(Settings(path), detector, FakeFaces())


@pytest.fixture
def client(app):
    return app.test_client()


def check_in(client, person=STUDENT):
    code = client.post("/api/proctor/students", json=person, headers=PROCTOR).json["access_code"]
    reply = client.post("/verify_student", json={**person, "access_code": code, "consent": True})
    assert reply.status_code == 200
    return reply.json["session_id"], {"Authorization": f"Bearer {reply.json['token']}"}


@pytest.fixture
def session(client):
    return check_in(client)


def jpeg(width=160, height=120):
    """A picture unlike the ones before it, as from a live camera."""
    image = RNG.integers(0, 255, (height, width, 3), np.uint8)
    return cv2.imencode(".jpg", image)[1].tobytes()


def send(client, session, events=(), frame=None, audio=None, rate=16000):
    data = {"events": json.dumps([{"type": e} for e in events]), "sample_rate": str(rate)}
    data["frame"] = (io.BytesIO(frame or jpeg()), "f.jpg")
    if audio is not None:
        data["audio"] = (io.BytesIO(audio), "a.pcm")
    return client.post(f"/api/sessions/{session[0]}/sample", data=data, headers=session[1])


class Clock:
    """Stands in for the time module: a wall clock that can jump and a steady one."""

    def __init__(self):
        self.wall, self.steady = time.time(), 50.0

    def time(self):
        return self.wall

    def monotonic(self):
        return self.steady

    def advance(self, seconds):
        self.wall += seconds
        self.steady += seconds


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(live_module, "time", clock)
    monkeypatch.setattr(store_module, "time", clock)
    return clock


def test_nobody_can_choose_a_guessable_proctor_token(tmp_path, monkeypatch):
    """Sixteen times "a" used to be accepted."""
    monkeypatch.setenv("AI_GUARDIAN_PROCTOR_TOKEN", "a" * 16)
    monkeypatch.setenv("AI_GUARDIAN_DB", str(tmp_path / "new.db"))
    with pytest.raises(ValueError, match="ai-guardian token"):
        create_app()


def test_wrong_tokens_do_not_lock_the_proctor_out(client):
    wrong = {"Authorization": "Bearer " + "a" * 16}
    for _ in range(12):
        assert client.get("/api/proctor/overview", headers=wrong).status_code == 401
    assert client.get("/api/proctor/overview", headers=PROCTOR).status_code == 200


def test_a_new_proctor_token_replaces_the_old_one_at_once(client, app):
    new = app.extensions["guardian"]["store"].new_proctor_token()
    assert client.get("/api/proctor/overview", headers=PROCTOR).status_code == 401
    headers = {"Authorization": f"Bearer {new}"}
    assert client.get("/api/proctor/overview", headers=headers).status_code == 200


@pytest.mark.parametrize(
    "method,path",
    [
        ("get", "/detections"), ("post", "/set_threshold"), ("get", "/api/proctor/overview"),
        ("get", "/api/proctor/sessions/x"), ("delete", "/api/proctor/sessions/x"),
        ("post", "/api/proctor/students"), ("post", "/api/proctor/flags/1/review"),
    ],
)
def test_proctor_routes_need_the_token(client, method, path):
    assert getattr(client, method)(path).status_code == 401
    wrong = {"Authorization": "Bearer wrong-é"}
    assert getattr(client, method)(path, headers=wrong).status_code == 401


def test_pages_and_security_headers(client):
    for path in ("/", "/proctor", "/healthz"):
        reply = client.get(path)
        assert reply.status_code == 200
        assert "default-src 'self'" in reply.headers["Content-Security-Policy"]
        assert "unsafe" not in reply.headers["Content-Security-Policy"]
    page = client.get("/").text
    assert "Desktop agent (optional)" in page and "<details open" not in page
    for text in (page, client.get("/proctor").text):
        assert text.index('id="message"') < text.index("<section")  # in view when it changes
        assert "6 hours" in text  # time between two check-ins counts as not seen
    assert "agree to be monitored" in page and "style=" not in page and "onclick" not in page


def test_verification(client):
    code = client.post("/api/proctor/students", json=STUDENT, headers=PROCTOR).json["access_code"]
    good = {**STUDENT, "access_code": code, "consent": True}
    assert client.post("/verify_student", json={**good, "consent": False}).status_code == 400
    assert client.post("/verify_student", json={**good, "access_code": "nope"}).status_code == 403
    assert client.post("/verify_student", json={**good, "student_id": "S-2"}).status_code == 403
    assert client.post("/verify_student", json={**good, "student_email": "x"}).status_code == 400
    assert client.post("/verify_student", json={**good, "student_name": 5}).status_code == 400
    assert client.post("/verify_student", data="junk").status_code == 400
    assert client.post("/verify_student", json=good).status_code == 200


def test_access_codes_may_be_typed_in_groups_or_capitals(client):
    code = client.post("/api/proctor/students", json=STUDENT, headers=PROCTOR).json["access_code"]
    grouped = f"\u00a0{code[:4]}-{code[4:8]}\u00a0{code[8:12]}\u2013{code[12:]} ".upper()
    typed = {**STUDENT, "access_code": grouped, "consent": True}
    assert client.post("/verify_student", json=typed).status_code == 200
    for wrong in (code[:-1], "", "- -"):
        reply = client.post("/verify_student", json={**typed, "access_code": wrong})
        assert reply.status_code in (400, 403)


def test_typos_of_classmates_do_not_lock_a_student_out(client):
    """A whole exam room can share one address."""
    code = client.post("/api/proctor/students", json=STUDENT, headers=PROCTOR).json["access_code"]
    for _ in range(12):
        client.post("/verify_student", json={**STUDENT, "access_code": "x", "consent": True})
    good = {**STUDENT, "access_code": code, "consent": True}
    assert client.post("/verify_student", json=good).status_code == 200


def test_name_may_be_typed_with_combining_accents_or_extra_spaces(client):
    person = {**STUDENT, "student_name": "Jos\u00e9 da Silva"}
    code = client.post("/api/proctor/students", json=person, headers=PROCTOR).json["access_code"]
    typed = {**person, "student_name": "Jose\u0301  da silva", "access_code": code, "consent": True}
    assert client.post("/verify_student", json=typed).status_code == 200


def test_repeated_check_ins_cannot_push_others_off_the_dashboard(client, session, app):
    store = app.extensions["guardian"]["store"]
    store.add_student("S-2", "Other", "o@example.edu")
    for _ in range(205):
        store.open_session("S-2")
    shown = client.get("/api/proctor/overview", headers=PROCTOR).json["sessions"]
    assert session[0] in [s["id"] for s in shown]


def test_closed_tabs_cannot_push_a_flag_off_the_dashboard(client, session, app, detector):
    """Closing the tab never ends a session, so such sessions look as if they still ran."""
    store = app.extensions["guardian"]["store"]
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    for _ in range(12):
        send(client, session)
    client.post(f"/api/sessions/{session[0]}/end", headers=session[1])
    for i in range(205):
        store.add_student(f"T-{i}", "Other", "o@example.edu")
        store.open_session(f"T-{i}")
    with store._db() as db:
        db.execute("UPDATE sessions SET last_seen=last_seen-300 WHERE ended_at IS NULL")
    store.add_student("S-2", "Late", "l@example.edu")
    running = store.open_session("S-2")[0]
    shown = [s["id"] for s in store.sessions()]
    assert shown[:2] == [running, session[0]]


def test_every_session_with_an_open_flag_is_listed(app):
    store = app.extensions["guardian"]["store"]
    store.add_student("S-1", "Test", "t@example.edu")
    flagged = [store.open_session("S-1")[0] for _ in range(230)]
    for session_id in flagged:
        store.add_flag(session_id, 0, 1, "phone", 0.9, [])
    assert set(flagged) <= {s["id"] for s in store.sessions()}


def test_new_check_in_ends_the_old_session(client, session):
    check_in(client)
    assert send(client, session).status_code == 401


def test_phone_leads_to_one_flag_that_can_be_reviewed(client, session, detector):
    pcm = np.zeros(8000, "<i2").tobytes()
    for _ in range(4):
        assert send(client, session, audio=pcm).status_code == 200
    detector.found = [Detection("person", 0.9), Detection("phone", 0.8)]
    for _ in range(12):
        send(client, session)
    flags = client.get("/detections", headers=PROCTOR).json
    assert len(flags) == 1 and flags[0]["label"] == "phone" and flags[0]["review"] == "pending"
    assert "phone-like object" in flags[0]["reasons"][0]

    path = f"/api/proctor/flags/{flags[0]['id']}/review"
    assert client.post(path, json={"review": "guilty"}, headers=PROCTOR).status_code == 400
    assert client.post(path, json={"review": "dismissed"}, headers=PROCTOR).status_code == 200
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert len(detail["timeline"]) == 16 and detail["flags"][0]["review"] == "dismissed"
    overview = client.get("/api/proctor/overview", headers=PROCTOR).json
    assert overview["sessions"][0]["pending"] == 0 and overview["signals"]["faces"] == "fake"


def send_steps(client, session, clock, count, spacing=0.5):
    for _ in range(count):
        clock.advance(spacing)
        assert send(client, session).status_code == 200


def test_setting_the_server_clock_back_does_not_block_a_student(client, session, clock, monkeypatch):
    monkeypatch.setattr(live_module, "MIN_INTERVAL", 0.2)
    send_steps(client, session, clock, 1)
    clock.wall -= 3600
    send_steps(client, session, clock, 1)


def test_a_network_outage_is_not_part_of_a_flag(client, session, detector, clock):
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    send_steps(client, session, clock, 12)
    detector.found = []
    clock.advance(600)
    send_steps(client, session, clock, 12)
    (flag,) = client.get("/detections", headers=PROCTOR).json
    assert flag["end_ts"] - flag["start_ts"] < 7


def test_evidence_does_not_add_up_across_an_outage(client, session, detector, clock):
    send_steps(client, session, clock, 8)
    detector.found = [Detection("person", 0.9), Detection("phone", 0.8)]
    send_steps(client, session, clock, 4)
    clock.advance(600)
    send_steps(client, session, clock, 3)
    assert client.get("/detections", headers=PROCTOR).json == []


def watch_phone(client, session, detector, clock, bursts):
    """Send (samples, seconds of silence before each of them) with a phone in view."""
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    for count, silence in bursts:
        send_steps(client, session, clock, count, spacing=silence)


@pytest.mark.parametrize(
    "bursts",
    [
        [(60, 10.5)],  # an honest slow uplink looks the same
        [(6, 0.5), (1, 10.5)] * 5,
    ],
)
def test_pauses_of_a_slow_line_do_not_prevent_a_flag(client, session, detector, clock, bursts):
    watch_phone(client, session, detector, clock, bursts)
    assert len(phone_flags(client)) == 1


def test_the_proctor_sees_a_pattern_of_long_pauses(client, session, detector, clock):
    """Pauses just over the limit keep evidence from adding up, so they must stand out."""
    watch_phone(client, session, detector, clock, [(6, 0.5), (1, 31.0)] * 5)
    assert phone_flags(client) == []
    (shown,) = client.get("/api/proctor/overview", headers=PROCTOR).json["sessions"]
    assert shown["gaps"] == 5
    events = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json["events"]
    assert [(e["type"], e["detail"]) for e in events] == [("no_samples", "for 31 s")] * 5


def not_seen(client, session_id):
    """(pauses, seconds in total) as the proctor sees them."""
    rows = client.get("/api/proctor/overview", headers=PROCTOR).json["sessions"]
    (row,) = [r for r in rows if r["id"] == session_id]
    return row["gaps"], round(row["unseen"])


def test_many_short_pauses_are_added_up(client, session, clock):
    """20 pauses of 29 s are 580 s in which nobody was seen, and used to leave no trace."""
    for _ in range(20):
        send_steps(client, session, clock, 2)
        send_steps(client, session, clock, 1, spacing=29)
    assert not_seen(client, session[0]) == (20, 580)
    assert client.get("/detections", headers=PROCTOR).json == []


@pytest.mark.parametrize("pause,expected", [(4.5, (0, 0)), (5.5, (1, 6))])
def test_a_pause_counts_from_five_seconds_on(client, session, clock, pause, expected):
    send_steps(client, session, clock, 2)
    send_steps(client, session, clock, 1, spacing=pause)
    assert not_seen(client, session[0]) == expected


def test_a_new_check_in_does_not_hide_the_time_away(client, session, clock):
    send_steps(client, session, clock, 2)
    client.post(f"/api/sessions/{session[0]}/end", headers=session[1])
    clock.advance(600)
    session = check_in(client)
    send_steps(client, session, clock, 2, spacing=1)
    assert not_seen(client, session[0]) == (1, 601)


def test_a_check_in_for_the_next_exam_starts_from_zero(client, session, clock):
    send_steps(client, session, clock, 2)
    clock.advance(7 * 3600)
    session = check_in(client)
    send_steps(client, session, clock, 2, spacing=1)
    assert not_seen(client, session[0]) == (0, 0)


def test_the_token_of_a_closed_tab_stops_working(client, session, clock):
    """Closing the tab does not end a session, so its token used to work for ever."""
    path = f"/api/sessions/{session[0]}"
    for _ in range(8):  # samples keep the session, even when the camera shows nothing
        clock.advance(3600)
        assert client.post(f"{path}/sample", data={"events": "[]"}, headers=session[1]).status_code == 200
    for hours, status in ((5, 200), (2, 401)):  # but reports of the desktop agent do not
        clock.advance(hours * 3600)
        reply = client.post(f"{path}/events", json={"events": [{"type": "app_clear"}]}, headers=session[1])
        assert reply.status_code == status
    assert send(client, session).status_code == 401
    assert send(client, check_in(client)).status_code == 200


def test_a_session_that_never_sent_a_sample_expires_too(client, session, clock):
    clock.advance(7 * 3600)
    assert send(client, session).status_code == 401


@pytest.mark.parametrize("picture", [{}, {"frame": jpeg()}])
def test_time_without_a_new_picture_is_time_not_seen(client, session, clock, picture):
    """No picture at all, or the last one again and again from a stopped camera."""
    def frozen_samples(count):
        for _ in range(count):
            clock.advance(0.5)
            data = {"events": "[]", **{k: (io.BytesIO(v), "f.jpg") for k, v in picture.items()}}
            path = f"/api/sessions/{session[0]}/sample"
            assert client.post(path, data=data, headers=session[1]).status_code == 200

    send_steps(client, session, clock, 2)
    frozen_samples(1)
    before = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json["last_seen"]
    frozen_samples(239)
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert detail["last_seen"] == before  # shown as "not seen for 120 s" while it lasts
    send_steps(client, session, clock, 1)
    assert not_seen(client, session[0]) == (1, pytest.approx(120, abs=1))


def test_a_stopped_camera_is_reported_once_and_never_scored(client, session, detector, clock):
    picture = jpeg()

    def samples(count, frame):
        for _ in range(count):
            clock.advance(0.5)
            assert send(client, session, frame=frame).status_code == 200

    def reported():
        path = f"/api/proctor/sessions/{session[0]}"
        return [e["type"] for e in client.get(path, headers=PROCTOR).json["events"]]

    samples(60, picture)  # 29.5 s after the first one
    assert reported() == []
    samples(200, picture)
    assert reported() == ["camera_still"]
    samples(1, None)  # a live picture
    samples(100, picture)
    assert reported() == ["camera_still"] * 2
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert detail["flags"] == [] and {p["risk"] for p in detail["timeline"]} == {0}


def test_a_pause_is_not_time_with_a_still_camera(client, session, clock):
    """A dark picture may repeat, and one repeat after a pause does not make 30 s of them."""
    dark = jpeg()

    def sample(pause):
        clock.advance(pause)
        return send(client, session, frame=dark).json["camera_still"]

    assert [sample(pause) for pause in (0.5, 31, 0.5)] == [False] * 3
    assert "camera_still" not in [kind for kind, _ in proctor_events(client, session[0])]
    # A slow line sends few samples. Each of them counts for 5 s at most.
    assert [sample(20) for _ in range(6)] == [False] * 4 + [True] * 2
    assert [kind for kind, _ in proctor_events(client, session[0])].count("camera_still") == 1


def test_the_student_is_told_what_the_proctor_sees(client, session, clock):
    picture = jpeg()
    answers = []
    for _ in range(70):
        clock.advance(0.5)
        answers.append(send(client, session, frame=picture).json["camera_still"])
    assert answers[:60] == [False] * 60 and answers[-1] is True
    clock.advance(0.5)
    assert send(client, session).json["camera_still"] is False


def test_samples_without_any_picture_are_reported(client, session, clock):
    path = f"/api/sessions/{session[0]}/sample"
    for _ in range(100):
        clock.advance(0.5)
        client.post(path, data={"events": "[]"}, headers=session[1])
    events = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json["events"]
    assert [e["type"] for e in events] == ["camera_still"]


def test_a_stopped_camera_cannot_push_a_session_off_the_dashboard(client, session, app, clock):
    """Only 200 sessions are listed, and the ones that are running come first."""
    for _ in range(130):
        clock.advance(0.5)
        data = {"events": "[]"}
        client.post(f"/api/sessions/{session[0]}/sample", data=data, headers=session[1])
    store = app.extensions["guardian"]["store"]
    store.add_student("S-2", "Other", "o@example.edu")
    for _ in range(205):
        store.open_session("S-2")
    assert session[0] in [s["id"] for s in store.sessions()]


def test_flag_start_is_the_time_of_its_first_step(client, session, detector, clock):
    """Browsers slow a hidden page down to one sample per second."""
    send_steps(client, session, clock, 8, spacing=1.0)
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    began = clock.wall
    send_steps(client, session, clock, 10, spacing=1.0)
    live = client.application.extensions["guardian"]["live"].get(session[0], 0.6)
    first_step = live.engine.flags[0].start
    (flag,) = client.get("/detections", headers=PROCTOR).json
    assert flag["start_ts"] == began + (first_step - 8 + 1) * 1.0


def test_events_are_logged_and_drive_risk(client, session):
    path = f"/api/sessions/{session[0]}/events"
    body = {"events": [{"type": "blocked_app", "detail": "anydesk"}]}
    assert client.post(path, json=body, headers=session[1]).status_code == 200
    for _ in range(10):
        send(client, session)
    assert client.get("/detections", headers=PROCTOR).json[0]["label"] == "app_switch"
    assert client.get(path, headers=session[1]).json[0]["detail"] == "anydesk"


def proctor_events(client, session_id):
    detail = client.get(f"/api/proctor/sessions/{session_id}", headers=PROCTOR).json
    return [(e["type"], e["detail"]) for e in detail["events"]]


def test_many_focus_changes_cannot_hide_a_paste(client, session):
    """Only the last 100 events used to be shown, whatever they were."""
    send(client, session, events=["paste"])
    for _ in range(4):
        send(client, session, events=["blur", "focus"] * 15)
    shown = [kind for kind, _ in proctor_events(client, session[0])]
    assert shown.count("paste") == 1 and shown.count("blur") == shown.count("focus") == 50
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert detail["events_cut"] == {"blur": 60, "focus": 60}


def test_a_list_with_all_events_is_not_called_cut(client, session):
    send(client, session, events=["blur"] * 50)
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert detail["events_cut"] == {} and len(detail["events"]) == 50


def test_a_student_cannot_write_to_the_proctor(client, session):
    """Only the desktop agent's report of a blocked app has a text: the name of the app."""
    note = "Break approved by Prof. Rao"
    for route in ("sample", "events"):
        for kind in ("paste", "blur", "window_change", "app_clear", "no_microphone"):
            events = [{"type": kind, "detail": note}]
            body = {"data": {"events": json.dumps(events)}} if route == "sample" else {"json": {"events": events}}
            path = f"/api/sessions/{session[0]}/{route}"
            assert client.post(path, headers=session[1], **body).status_code == 400
    assert proctor_events(client, session[0]) == []


def test_the_exam_page_cannot_speak_for_the_desktop_agent(client, session):
    for kind in ("window_change", "blocked_app", "app_clear"):
        assert send(client, session, events=[kind]).status_code == 400
    assert proctor_events(client, session[0]) == []


def test_editing_the_roster_does_not_rename_old_evidence(client, session, detector):
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    for _ in range(12):
        send(client, session)
    other = {**STUDENT, "student_name": "Somebody Else"}
    new = check_in(client, other)
    rows = client.get("/api/proctor/overview", headers=PROCTOR).json["sessions"]
    assert {r["id"]: r["name"] for r in rows} == {session[0]: "Test Student", new[0]: "Somebody Else"}
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert detail["name"] == "Test Student" and detail["flags"]


OLD_SCHEMA = """
CREATE TABLE students (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, code_hash TEXT NOT NULL,
    added_at REAL NOT NULL
);
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL,
    consent_at REAL NOT NULL, started_at REAL NOT NULL, last_seen REAL NOT NULL, ended_at REAL
);
"""


@pytest.fixture
def old_database(tmp_path):
    """The tables that are not here have not changed or are new; both are made on opening."""
    path, now = tmp_path / "old.db", time.time()
    with sqlite3.connect(path) as db:
        db.executescript(OLD_SCHEMA)
        db.execute("INSERT INTO students VALUES ('S-1', 'Asha', 'a@example.edu', ?, ?)", (digest("0abc"), now))
        db.execute("INSERT INTO sessions VALUES ('old', 'S-1', ?, ?, ?, ?, NULL)", (digest("t"), now, now, now))
    db.close()
    return path


def test_an_old_session_whose_student_was_deleted_by_hand_does_not_stop_the_upgrade(old_database):
    """The sqlite3 program does not enforce foreign keys unless it is told to."""
    with sqlite3.connect(old_database) as db:
        db.execute("DELETE FROM students")
    db.close()
    (row,) = Store(old_database).sessions()
    assert row["name"] == "S-1"


def test_no_other_program_can_write_during_the_upgrade(old_database, monkeypatch):
    """Two programs that both find the column missing would both try to add it."""
    upgrade = Store._upgrade

    def try_to_write(db):
        other = sqlite3.connect(old_database, timeout=0)
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            other.execute("BEGIN IMMEDIATE")
        other.close()
        upgrade(db)

    monkeypatch.setattr(Store, "_upgrade", staticmethod(try_to_write))
    assert Store(old_database).sessions()[0]["name"] == "Asha"


def test_a_database_from_before_the_names_were_copied_still_works(old_database):
    path, now = old_database, time.time()
    for _ in range(2):  # opening it again changes nothing
        store = Store(path)
    store.add_student("S-1", "Renamed", "a@example.edu")
    assert store.session_active("old", "t")
    store.add_point("old", now + 60, 0.0, "normal", new_picture=True)
    (row,) = store.sessions()
    assert (row["name"], row["gaps"], round(row["unseen"])) == ("Asha", 1, 60)
    assert store.session_detail("old")["name"] == "Asha"
    new, _ = store.open_session("S-1")
    assert store.session_detail(new)["name"] == "Renamed"


@pytest.mark.parametrize("kind", ["no_microphone", "no_sound"])
def test_missing_sound_is_listed_and_does_not_change_the_score(client, session, kind):
    assert send(client, session, events=[kind]).status_code == 200
    for _ in range(12):
        assert send(client, session).status_code == 200
    detail = client.get(f"/api/proctor/sessions/{session[0]}", headers=PROCTOR).json
    assert [e["type"] for e in detail["events"]] == [kind]
    assert {p["risk"] for p in detail["timeline"]} == {0} and detail["flags"] == []


def test_events_sent_again_after_a_lost_reply_count_once(client, session):
    """The page cannot tell a lost request from a lost reply, so it sends events again."""
    path = f"/api/sessions/{session[0]}/events"
    first = {"type": "paste", "number": 1}
    for batch in ([first], [first, {"type": "blur", "number": 2}]):
        data = {"events": json.dumps(batch)}
        reply = client.post(f"/api/sessions/{session[0]}/sample", data=data, headers=session[1])
        assert reply.status_code == 200
    assert [e["type"] for e in client.get(path, headers=session[1]).json] == ["blur", "paste"]


def test_one_odd_event_number_does_not_silence_the_next_events(client, session):
    for number, kind in ((10**15, "paste"), (1, "tab_hidden")):
        data = {"events": json.dumps([{"type": kind, "number": number}])}
        reply = client.post(f"/api/sessions/{session[0]}/sample", data=data, headers=session[1])
        assert reply.status_code == 200
    logged = client.get(f"/api/sessions/{session[0]}/events", headers=session[1]).json
    assert [e["type"] for e in logged] == ["tab_hidden", "paste"]


def phone_flags(client):
    return [f for f in client.get("/detections", headers=PROCTOR).json if f["label"] == "phone"]


def test_a_held_paste_key_does_not_switch_the_monitoring_off(client, session, detector, app):
    """The page sends a refused sample's events again, so one refusal would never end."""
    for _ in range(8):
        assert send(client, session, events=["paste"] * 50).status_code == 200
    detector.found = [Detection("person", 0.9), Detection("phone", 0.9)]
    for _ in range(12):
        assert send(client, session, events=["paste"] * 50).status_code == 200
    assert phone_flags(client)
    stored = [e["type"] for e in app.extensions["guardian"]["store"].events(session[0], limit=5000)]
    assert stored.count("paste") == 300 and stored.count("event_flood") == 1


def test_an_event_flood_cannot_hide_a_blocked_app(client, session, app):
    path = f"/api/sessions/{session[0]}/events"
    body = {"events": [{"type": "focus"}] * 50}
    for _ in range(20):
        assert client.post(path, json=body, headers=session[1]).status_code == 200
    report = {"events": [{"type": "blocked_app", "detail": "anydesk"}]}
    assert client.post(path, json=report, headers=session[1]).json["stored"] == 0
    for _ in range(10):
        send(client, session)
    assert client.get("/detections", headers=PROCTOR).json[0]["label"] == "app_switch"
    assert len(app.extensions["guardian"]["store"].events(session[0], limit=5000)) == 301


def test_a_flood_is_reported_once_however_long_it_lasts(client, session, app, clock):
    for flood in (1, 2):
        for _ in range(40):  # ten a second for over three minutes
            clock.advance(5)
            assert send(client, session, events=["paste"] * 50).status_code == 200
        stored = app.extensions["guardian"]["store"].events(session[0], limit=5000)
        assert [e["type"] for e in stored].count("event_flood") == flood
        clock.advance(120)


def test_bad_samples_are_rejected(client, session):
    for number in (0, -1, "1", True, 1.5):
        data = {"events": json.dumps([{"type": "paste", "number": number}])}
        reply = client.post(f"/api/sessions/{session[0]}/sample", data=data, headers=session[1])
        assert reply.status_code == 400
    assert send(client, session, frame=b"not a jpeg").status_code == 400
    assert send(client, session, events=["hack"]).status_code == 400
    assert send(client, session, audio=b"\0" * 3).status_code == 400
    assert send(client, session, audio=b"\0\0", rate=1).status_code == 400
    assert send(client, (session[0], {"Authorization": "Bearer no"})).status_code == 401
    assert send(client, session, frame=b"\xff" * (3 << 20)).status_code == 413


@pytest.mark.parametrize("path", ["/verify_student", "/api/sessions/{}/sample", "/api/sessions/{}/events"])
def test_deeply_nested_json_is_a_bad_request(client, session, app, path):
    app.testing = False  # answer as in production instead of raising
    nested = "[" * 200_000
    body = {"data": {"events": nested}} if path.endswith("sample") else {
        "data": nested, "content_type": "application/json"}
    assert client.post(path.format(session[0]), headers=session[1], **body).status_code == 400


def test_image_size_is_checked_before_decoding():
    data = bytearray(jpeg(64, 48))
    assert jpeg_size(bytes(data)) == (64, 48)
    at = data.index(b"\xff\xc0")
    data[at + 5 : at + 9] = b"\xff\xff\xff\xff"
    with pytest.raises(ValueError, match="reasonable"):
        decode_jpeg(bytes(data))
    assert jpeg_size(b"\xff\xd8\xff") is None


def segment(marker, payload):
    return b"\xff" + bytes([marker]) + struct.pack(">H", len(payload) + 2) + payload


def test_size_check_cannot_be_fooled_by_a_marker_without_length():
    """A decoder skips the bare RST0 marker; reading a length after it finds a fake header."""
    big = cv2.imencode(".jpg", np.zeros((3000, 3000, 3), np.uint8))[1].tobytes()
    data = bytearray(b"\xff\xd8\xff\xd0" + segment(0xE1, bytes(64998)) * 2 + big[2:])
    at = 4 + 0xFFE1  # where a parser lands that takes the next marker, FF E1, for a length
    fake = segment(0xC0, struct.pack(">BHHB", 8, 64, 64, 1) + bytes(3))
    data[at : at + len(fake)] = fake
    with pytest.raises(ValueError, match="reasonable"):
        decode_jpeg(bytes(data))


def test_jpeg_with_thousands_of_scans_is_rejected():
    image = np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8)
    progressive = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])[1].tobytes()
    assert decode_jpeg(progressive).shape == (64, 64, 3)  # about ten scans is normal
    start = progressive.index(b"\xff\xda")
    scan = progressive[start : progressive.index(b"\xff", start + 2)]
    bomb = progressive[:-2] + scan * 1000 + b"\xff\xd9"
    with pytest.raises(ValueError, match="scans"):
        decode_jpeg(bomb)


def test_sample_rate_limit(client, session, monkeypatch):
    monkeypatch.setattr(live_module, "MIN_INTERVAL", 60.0)
    assert send(client, session).status_code == 200
    assert send(client, session).status_code == 429


def test_a_too_early_sample_is_refused_before_it_is_decoded(client, session, monkeypatch):
    assert send(client, session).status_code == 200
    monkeypatch.setattr(live_module, "MIN_INTERVAL", 60.0)
    decoded = []
    monkeypatch.setattr(app_module, "decode_jpeg", decoded.append)
    assert send(client, session).status_code == 429
    assert decoded == []


def test_one_student_occupies_one_analysis_at_a_time(app, session, detector):
    """Parallel samples of one session are refused, not queued on server threads."""
    entered, release = threading.Event(), threading.Event()

    def slow(frame):
        entered.set()
        release.wait(10)
        return []

    detector.detect = slow
    first = threading.Thread(target=send, args=(app.test_client(), session))
    first.start()
    try:
        assert entered.wait(10)
        assert send(app.test_client(), session).status_code == 429
    finally:
        release.set()
        first.join()


def test_threshold_change_does_not_wait_for_or_block_a_sample(client, session, app):
    live = app.extensions["guardian"]["live"]
    with live.get(session[0], 0.6).turn():  # a sample is being analysed
        change = threading.Thread(target=live.set_threshold, args=(0.8,), daemon=True)
        change.start()
        change.join(5)
        assert not change.is_alive()
    assert live.get(session[0], 0.6).engine.config.threshold == 0.8


def test_a_threshold_change_survives_an_outage(client, session, clock, app):
    """The change reaches the engine that it looked up, even if evidence is dropped just then."""
    send_steps(client, session, clock, 1)
    live = app.extensions["guardian"]["live"].get(session[0], 0.6)
    engine = live.engine
    send_steps(client, session, clock, 1, spacing=600)
    engine.set_threshold(0.8)
    assert live.engine.config.threshold == 0.8


def test_uploads_never_touch_the_disk(client, session, tmp_path, monkeypatch):
    image = jpeg(1300, 900)
    assert len(image) > 500_000
    body = (
        b'--x\r\nContent-Disposition: form-data; name="frame"; filename="f.jpg"\r\n\r\n'
        + image + b"\r\n--x--\r\n"
    )
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "missing"))  # writing would fail
    reply = client.post(
        f"/api/sessions/{session[0]}/sample", data=body, headers=session[1],
        content_type="multipart/form-data; boundary=x",
    )
    assert reply.status_code == 200


def test_audio_interface_at_192_khz_is_accepted(client, session):
    second = np.zeros(192_000, "<i2").tobytes()
    assert send(client, session, audio=second, rate=192_000).status_code == 200


def test_sample_in_flight_while_the_proctor_deletes_the_session(client, session, app, detector):
    def delete_now(frame):
        path = f"/api/proctor/sessions/{session[0]}"
        assert app.test_client().delete(path, headers=PROCTOR).status_code == 200
        return []

    detector.detect = delete_now
    assert send(client, session).status_code == 401
    assert session[0] not in app.extensions["guardian"]["live"]._items


def test_events_in_flight_while_the_proctor_deletes_the_session(client, session, app, monkeypatch):
    live, parse = app.extensions["guardian"]["live"], app_module._parse_events

    def delete_now(raw, allowed):
        path = f"/api/proctor/sessions/{session[0]}"
        assert app.test_client().delete(path, headers=PROCTOR).status_code == 200
        return parse(raw, allowed)

    monkeypatch.setattr(app_module, "_parse_events", delete_now)
    app.testing = False  # answer as in production instead of raising
    body = {"events": [{"type": "paste"}]}
    path = f"/api/sessions/{session[0]}/events"
    assert client.post(path, json=body, headers=session[1]).status_code == 401
    assert session[0] not in live._items


def test_threshold(client, session):
    for bad in (0, 1.5, "0.5", True, None, float("nan")):
        reply = client.post("/set_threshold", json={"threshold": bad}, headers=PROCTOR)
        assert reply.status_code == 400
    send(client, session)
    assert client.post("/set_threshold", json={"threshold": 0.8}, headers=PROCTOR).status_code == 200
    live = client.application.extensions["guardian"]["live"]
    assert live.get(session[0], 0.1).engine.config.threshold == 0.8
    assert client.get("/api/proctor/overview", headers=PROCTOR).json["threshold"] == 0.8


def test_end_delete_and_retention(client, session, app):
    send(client, session, events=["paste"])
    assert client.post(f"/api/sessions/{session[0]}/end", headers=session[1]).status_code == 200
    assert send(client, session).status_code == 401
    store = app.extensions["guardian"]["store"]
    with sqlite3.connect(store.path) as db:
        db.execute("UPDATE sessions SET last_seen=?", (time.time() - 10 * 86400,))
        db.execute("UPDATE students SET added_at=?", (time.time() - 10 * 86400,))
    db.close()
    assert store.purge(30) == 0 and store.purge(5) == 1
    with sqlite3.connect(store.path) as db:
        for table in ("students", "sessions", "events", "timeline", "flags"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    db.close()
    path = f"/api/proctor/sessions/{session[0]}"
    assert client.delete(path, headers=PROCTOR).status_code == 404


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_other_users_of_the_machine_cannot_read_the_database(app, session):
    path = app.extensions["guardian"]["store"].path
    for name in (path, path + "-wal"):
        if os.path.exists(name):
            assert os.stat(name).st_mode & 0o077 == 0


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_an_older_database_is_closed_to_other_users(tmp_path):
    path = tmp_path / "old.db"
    Store(path).add_student("S-1", "Test", "t@example.edu")
    reader = sqlite3.connect(path)  # as long as somebody reads, SQLite keeps its side files
    try:
        reader.execute("SELECT * FROM students").fetchall()
        files = sorted(tmp_path.iterdir())
        assert [f.name for f in files] == ["old.db", "old.db-shm", "old.db-wal"]
        for file in files:
            file.chmod(0o644)
        Store(path)
        assert [oct(f.stat().st_mode & 0o777) for f in files] == ["0o600"] * 3
    finally:
        reader.close()


def test_a_database_whose_mode_cannot_change_still_opens(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise PermissionError("not the owner")

    monkeypatch.setattr(os, "chmod", refuse)
    assert Store(tmp_path / "shared.db").sessions() == []


def test_secrets_are_not_stored_in_clear(session, app):
    content = "".join(
        str(tuple(r.values())) for t in ("students", "sessions", "settings")
        for r in app.extensions["guardian"]["store"]._rows(f"SELECT * FROM {t}")
    )
    assert session[1]["Authorization"].split()[1] not in content and TOKEN not in content


def test_desktop_agent_over_http(app, client, session):
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    server = make_server("127.0.0.1", 0, app, threaded=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url, token = f"http://127.0.0.1:{server.port}", session[1]["Authorization"].split()[1]
        post_events(url, session[0], token, [{"type": "blocked_app", "detail": "discord"}])
    finally:
        server.shutdown()
    assert client.get(f"/api/sessions/{session[0]}/events", headers=session[1]).json[0]["detail"] == "discord"
    with pytest.raises(ValueError, match="https"):
        run_agent("http://exam.example.edu", session[0], token)


def test_the_agent_does_not_call_a_wrong_token_an_ended_session(monkeypatch, capsys):
    def refuse(server, *_):
        raise urllib.error.HTTPError(server, 401, "no", None, None)

    monkeypatch.setattr(agent_module, "post_events", refuse)
    monkeypatch.setattr(agent_module.AppMonitor, "poll", lambda self: [])
    run_agent("http://127.0.0.1:1", "s", "wrong", interval=0)
    assert "Token not accepted, or the session has ended" in capsys.readouterr().out


def test_a_restarted_agent_clears_an_app_that_was_closed_meanwhile(monkeypatch):
    """The server keeps "blocked app open" until it hears otherwise."""
    sent = []

    def post(server, session_id, token, events):
        if sent:
            raise urllib.error.HTTPError(server, 401, "ended", None, None)
        sent.extend(e["type"] for e in events)

    monkeypatch.setattr(agent_module, "post_events", post)
    polls = iter([[{"type": "blocked_app", "detail": "discord"}]])
    monkeypatch.setattr(agent_module.AppMonitor, "poll", lambda self: next(polls, [{"type": "window_change"}]))
    run_agent("http://127.0.0.1:1", "s", "t", interval=0)
    assert sent == ["app_clear", "blocked_app"]  # in this order: a running app stays reported
