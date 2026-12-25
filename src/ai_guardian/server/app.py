"""Flask application: student page, proctor page and JSON API."""

from __future__ import annotations

import hmac
import io
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from functools import wraps

import numpy as np
from flask import Flask, Request, abort, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from ..audio.features import to_mono_16k
from ..fusion.scorers import load_scorer
from ..pipeline import EVENT_TYPES, Observation
from .live import Event, LiveSessions, TooFast, decode_jpeg
from .store import Store

log = logging.getLogger(__name__)

STUDENT_ID = re.compile(r"[A-Za-z0-9_-]{1,32}")
EMAIL = re.compile(r"[^@\s]{1,64}@[^@\s]{1,185}\.[^@\s.]{2,63}")
REVIEWS = ("pending", "confirmed", "dismissed")
MIN_TOKEN = 16


@dataclass(frozen=True)
class Settings:
    proctor_token: str
    database: str = "instance/guardian.db"
    model: str | None = None  # .joblib or .keras; None = transparent rules
    yolo_weights: str | None = None  # None = object detection off
    retention_days: float = 30.0
    threshold: float = 0.6

    def __post_init__(self):
        if len(self.proctor_token) < MIN_TOKEN:
            raise ValueError(
                f"AI_GUARDIAN_PROCTOR_TOKEN must be set to at least {MIN_TOKEN} characters, e.g. "
                'python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        if not 0 < self.retention_days <= 3650:
            raise ValueError("retention must be between 0 and 3650 days")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            proctor_token=env("AI_GUARDIAN_PROCTOR_TOKEN", ""),
            database=env("AI_GUARDIAN_DB", cls.database),
            model=env("AI_GUARDIAN_MODEL") or None,
            yolo_weights=env("AI_GUARDIAN_YOLO") or None,
            retention_days=float(env("AI_GUARDIAN_RETENTION_DAYS", cls.retention_days)),
        )


class FailureLimiter:
    """Block an address after too many failed attempts in a time window."""

    def __init__(self, limit: int = 10, window: float = 300):
        self.limit, self.window = limit, window
        self._failures: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def blocked(self, key: str) -> bool:
        with self._lock:
            times = self._failures.get(key)
            while times and times[0] < time.monotonic() - self.window:
                times.popleft()
            if times is not None and not times:
                del self._failures[key]
            return bool(times) and len(times) >= self.limit

    def fail(self, key: str) -> None:
        with self._lock:
            self._failures[key].append(time.monotonic())


class InMemoryRequest(Request):
    """Werkzeug moves uploads over 500 KB to a temporary file; we promise not to."""

    def _get_file_stream(self, *args, **kwargs):
        return io.BytesIO()


def _bearer() -> str:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def _json_body() -> dict:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        abort(400, "expected a JSON object")
    return body


def _text(body: dict, key: str, limit: int, required: bool = True) -> str:
    value = body.get(key, "")
    if not isinstance(value, str) or len(value) > limit or not (value.isprintable()):
        abort(400, f"invalid {key}")
    value = value.strip()
    if required and not value:
        abort(400, f"missing {key}")
    return value


def _student_fields(body: dict) -> tuple[str, str, str]:
    student_id = _text(body, "student_id", 32)
    name, email = _text(body, "student_name", 80), _text(body, "student_email", 254)
    if not STUDENT_ID.fullmatch(student_id):
        abort(400, "student_id may contain letters, digits, - and _")
    if not EMAIL.fullmatch(email):
        abort(400, "invalid student_email")
    return student_id, name, email


def _parse_events(raw) -> list[Event]:
    if not isinstance(raw, list) or len(raw) > 50:
        abort(400, "events must be a list of at most 50 items")
    events = []
    for item in raw:
        if not isinstance(item, dict) or item.get("type") not in EVENT_TYPES:
            abort(400, "unknown event type")
        number = item.get("number")
        if number is not None and (type(number) is not int or number < 1):
            abort(400, "event number must be a positive integer")
        events.append(Event(item["type"], _text(item, "detail", 80, required=False), number))
    return events


def _parse_audio() -> np.ndarray | None:
    part = request.files.get("audio")
    if part is None:
        return None
    raw = part.read()
    try:
        rate = int(request.form.get("sample_rate", ""))
    except ValueError:
        abort(400, "invalid sample_rate")
    if not 8000 <= rate <= 192000 or len(raw) % 2 or len(raw) > rate * 2 * 3:
        abort(400, "audio must be at most 3 s of 16-bit mono PCM at 8-192 kHz")
    return to_mono_16k(np.frombuffer(raw, "<i2"), rate) if raw else None


def _parse_image(name: str) -> np.ndarray | None:
    part = request.files.get(name)
    if part is None:
        return None
    try:
        return decode_jpeg(part.read())
    except ValueError as exc:
        abort(400, f"{name}: {exc}")


def create_app(settings: Settings | None = None, detector=None, faces=None) -> Flask:
    """Build the app. ``detector`` and ``faces`` can be injected for tests."""
    settings = settings or Settings.from_env()
    app = Flask(__name__)
    app.request_class = InMemoryRequest
    app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024
    app.json.sort_keys = False

    store = Store(settings.database)
    scorer = load_scorer(settings.model)
    if detector is None and settings.yolo_weights:
        from ..vision import ObjectDetector

        detector = ObjectDetector(settings.yolo_weights)
    if faces is None:
        from ..vision import FaceAnalyser

        faces = FaceAnalyser()
    live = LiveSessions(store, scorer, detector, faces)
    limiter = FailureLimiter()
    app.extensions["guardian"] = {"store": store, "live": live, "limiter": limiter}
    signals = {
        "scorer": scorer.name,
        "objects": "yolo" if detector else "off",
        "faces": getattr(faces, "backend", "custom"),
    }

    purge_state = {"next": 0.0}

    @app.before_request
    def retention():
        if time.time() >= purge_state["next"]:
            purge_state["next"] = time.time() + 3600
            if removed := store.purge(settings.retention_days):
                log.info("retention: deleted %d old sessions", removed)

    @app.after_request
    def headers(response):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; media-src 'self' blob:; "
            "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Permissions-Policy"] = (
            "camera=(self), microphone=(self), display-capture=(self), geolocation=()"
        )
        if not request.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(message=error.description), error.code

    def proctor_only(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            key = f"proctor:{request.remote_addr}"
            if limiter.blocked(key):
                abort(429, "too many failed attempts, try again later")
            if not hmac.compare_digest(_bearer().encode(), settings.proctor_token.encode()):
                limiter.fail(key)
                abort(401, "proctor token required")
            return view(*args, **kwargs)

        return wrapped

    def student_session(view):
        @wraps(view)
        def wrapped(session_id):
            if not store.session_active(session_id, _bearer()):
                abort(401, "unknown or ended session")
            return view(session_id)

        return wrapped

    def threshold() -> float:
        return store.threshold(settings.threshold)

    # pages
    @app.get("/")
    def student_page():
        return render_template("student.html", retention_days=settings.retention_days)

    @app.get("/proctor")
    def proctor_page():
        return render_template("proctor.html")

    @app.get("/healthz")
    def health():
        return jsonify(status="ok")

    # student API
    @app.post("/verify_student")
    def verify_student():
        body = _json_body()
        student_id, name, email = _student_fields(body)
        code = _text(body, "access_code", 64)
        if body.get("consent") is not True:
            abort(400, "consent is required before monitoring can start")
        # A right code always gets in: it has 64 random bits, so the limit is not what stops
        # guessing, and an exam room behind one address must not be locked out by one person.
        if not store.check_student(student_id, name, email, code):
            key = f"student:{request.remote_addr}"
            if limiter.blocked(key):
                abort(429, "too many failed attempts from this network, check your details")
            limiter.fail(key)
            abort(403, "details do not match the exam roster")
        session_id, token = store.open_session(student_id)
        return jsonify(message="Student verified.", session_id=session_id, token=token)

    @app.post("/api/sessions/<session_id>/sample")
    @student_session
    def sample(session_id):
        try:
            raw_events = json.loads(request.form.get("events", "[]"))
        except ValueError:
            abort(400, "events must be JSON")
        events = _parse_events(raw_events)
        session = live.get(session_id, threshold())
        try:
            with session.turn():
                observation = Observation(
                    frame=_parse_image("frame"), audio=_parse_audio(), screen=_parse_image("screen")
                )
                session.process(observation, events)
        except TooFast:
            abort(429, "samples are arriving too fast")
        except sqlite3.IntegrityError:  # the proctor deleted the session in the meantime
            live.drop(session_id)
            abort(401, "unknown or ended session")
        return jsonify(status="ok")

    @app.post("/api/sessions/<session_id>/events")
    @student_session
    def add_events(session_id):
        events = _parse_events(_json_body().get("events"))
        session = live.get(session_id, threshold())
        try:
            session.count_events(len(events))
        except TooFast:
            abort(429, "events are arriving too fast")
        store.add_events(session_id, [(e.type, e.detail) for e in events])
        session.pending.extend(e.type for e in events)
        return jsonify(status="ok", stored=len(events))

    @app.get("/api/sessions/<session_id>/events")
    @student_session
    def own_events(session_id):
        return jsonify(store.events(session_id))

    @app.post("/api/sessions/<session_id>/end")
    @student_session
    def end_session(session_id):
        store.end_session(session_id)
        live.drop(session_id)
        return jsonify(status="ended")

    # proctor API
    @app.get("/api/proctor/overview")
    @proctor_only
    def overview():
        return jsonify(
            now=time.time(), threshold=threshold(), signals=signals,
            retention_days=settings.retention_days, sessions=store.sessions(),
        )

    @app.get("/api/proctor/sessions/<session_id>")
    @proctor_only
    def session_detail(session_id):
        return jsonify(store.session_detail(session_id) or abort(404, "no such session"))

    @app.delete("/api/proctor/sessions/<session_id>")
    @proctor_only
    def delete_session(session_id):
        if not store.delete_session(session_id):
            abort(404, "no such session")
        live.drop(session_id)
        return jsonify(status="deleted")

    @app.post("/api/proctor/students")
    @proctor_only
    def add_student():
        student_id, name, email = _student_fields(_json_body())
        code = store.add_student(student_id, name, email)
        return jsonify(student_id=student_id, access_code=code), 201

    @app.post("/api/proctor/flags/<int:flag_id>/review")
    @proctor_only
    def review_flag(flag_id):
        body = _json_body()
        if body.get("review") not in REVIEWS:
            abort(400, f"review must be one of {', '.join(REVIEWS)}")
        if not store.review_flag(flag_id, body["review"], _text(body, "note", 500, required=False)):
            abort(404, "no such flag")
        return jsonify(status="ok")

    @app.get("/detections")
    @proctor_only
    def detections():
        return jsonify(store.flags())

    @app.post("/set_threshold")
    @proctor_only
    def set_threshold():
        value = _json_body().get("threshold")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            abort(400, "threshold must be a number")
        if not math.isfinite(value) or not 0.1 <= value <= 0.99:
            abort(400, "threshold must be between 0.1 and 0.99")
        store.set_threshold(float(value))
        live.set_threshold(float(value))
        return jsonify(message=f"Threshold set to {value:.2f}.", threshold=float(value))

    return app
