"""In-memory analysis state for active sessions."""

from __future__ import annotations

import struct
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Sequence
from contextlib import contextmanager
from typing import NamedTuple

import cv2
import numpy as np

from .. import CLASSES
from ..fusion.risk import Flag, RiskConfig, RiskEngine
from ..fusion.windows import WINDOW
from ..pipeline import FeatureExtractor, Observation, thumbnail
from .store import SHORT_GAP, Store

MAX_PIXELS = 1920 * 1200
MAX_SCANS = 32  # progressive files have about 10; each scan costs a pass over the image
MIN_INTERVAL = 0.2  # seconds between samples of one session
# Seconds without a sample after which earlier evidence no longer counts. Longer than the
# page's request timeout, so that a slow line does not look like an outage.
MAX_GAP = 30.0
MAX_EVENTS = 300  # stored per session and minute


class TooFast(Exception):
    """The client sent samples faster than an honest page would."""


class Event(NamedTuple):
    type: str
    detail: str = ""
    number: int | None = None  # counts up in the exam page; the desktop agent sends none


def jpeg_size(data: bytes) -> tuple[int, int] | None:
    """(width, height) from a JPEG header, read before decoding any pixels."""
    if data[:2] != b"\xff\xd8":
        return None
    at = 2
    while at + 9 <= len(data):
        if data[at] != 0xFF:
            return None
        marker = data[at + 1]
        if marker == 0xFF:  # fill byte
            at += 1
            continue
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
            height, width = struct.unpack_from(">HH", data, at + 5)
            return width, height
        # A header needs none of these. They have no length field, so reading one would
        # make us skip to a different place than the decoder does.
        if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xDA:
            return None
        at += 2 + struct.unpack_from(">H", data, at + 2)[0]
    return None


def decode_jpeg(data: bytes) -> np.ndarray:
    """Decode an untrusted JPEG; reject other formats and huge dimensions."""
    size = jpeg_size(data)
    if size is None or not 16 <= min(size) or size[0] * size[1] > MAX_PIXELS:
        raise ValueError("image must be a JPEG of reasonable size")
    if data.count(b"\xff\xda") > MAX_SCANS:
        raise ValueError("JPEG has too many scans")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 16:
        raise ValueError("cannot decode image")
    return image


class Locked:
    """Serialise calls to a model shared by several sessions."""

    def __init__(self, model):
        self._model, self._lock = model, threading.Lock()

    def detect(self, frame):
        with self._lock:
            return self._model.detect(frame)

    def analyse(self, frame):
        with self._lock:
            return self._model.analyse(frame)

    def predict_proba(self, windows, frames):
        with self._lock:
            return self._model.predict_proba(windows, frames)


class LiveSession:
    def __init__(self, session_id: str, store: Store, scorer, detector, faces, threshold: float):
        self.session_id, self.store, self.scorer = session_id, store, scorer
        self.extractor = FeatureExtractor(detector, faces)
        self.engine = RiskEngine(RiskConfig(threshold=threshold))
        self.features: deque[np.ndarray] = deque(maxlen=WINDOW)
        self.frames: deque[np.ndarray] = deque(maxlen=WINDOW)
        self.pending: deque[str] = deque(maxlen=200)
        self.lock = threading.Lock()
        self._last = -MIN_INTERVAL
        # Numbers of the latest events; more than the page can have on its way at once.
        self._seen: deque[int] = deque(maxlen=200)
        self._events_lock = threading.Lock()
        self._event_times: deque[float] = deque()  # of the events stored in the last minute
        self._flooded = float("-inf")  # when an event was last left out
        # When each recent step came in, on a clock that nobody can set back.
        self._steps: deque[float] = deque(maxlen=self.engine.config.span)
        self._picture: int | None = None  # hash of the last camera picture
        self._still = 0.0  # seconds of samples since it was new
        self._flag: tuple[Flag, int] | None = None  # (engine flag, database row)

    def _start_over(self) -> None:
        """Forget the evidence, and close any open flag at its last sample.

        Otherwise a flag would cover a network outage, and steps from before and
        after it would add up as if they had followed each other.
        """
        self.features.clear()
        self.frames.clear()
        self.engine.reset()
        self._flag = None

    @contextmanager
    def turn(self):
        """Reserve the session for one sample; enter this before decoding anything.

        A client that sends too much is refused at once, so it can never hold
        more than one server thread.
        """
        if not self.lock.acquire(blocking=False):
            raise TooFast
        try:
            now = time.monotonic()
            if now - self._last < MIN_INTERVAL:
                raise TooFast
            self._last = now
            yield
        finally:
            self.lock.release()

    def store_events(self, events: Sequence[Event]) -> int:
        """List events for the proctor and return how many were stored.

        A held paste key sends hundreds of them. The caller scores them all, but the
        ones over the limit are not stored: they would fill the disk and bury the rest.
        """
        now, times, notice = time.monotonic(), self._event_times, []
        with self._events_lock:  # the desktop agent reports while a sample is analysed
            while times and now - times[0] >= 60:
                times.popleft()
            kept = [(e.type, e.detail) for e in events[: MAX_EVENTS - len(times)]]
            times.extend([now] * len(kept))
            if len(kept) < len(events):
                if now - self._flooded >= 60:  # say it once per flood
                    notice = [("event_flood", f"over {MAX_EVENTS} a minute, the rest is not listed")]
                self._flooded = now
        if kept or notice:
            self.store.add_events(self.session_id, kept + notice)
        return len(kept)

    @property
    def camera_still(self) -> bool:
        return self._still > MAX_GAP

    def _is_new(self, frame: np.ndarray | None, silence: float) -> bool:
        """Whether this picture differs from the last one; tell the proctor if none does.

        A stopped camera gives the same picture for ever. A live one has noise, so its
        pictures differ, except when they are almost black.
        """
        picture = self._picture if frame is None else hash(frame.tobytes())
        if picture != self._picture:
            self._picture, self._still = picture, 0.0
            return True
        reported = self.camera_still
        self._still += min(silence, SHORT_GAP)  # a pause says nothing about the camera
        if self.camera_still and not reported:
            # Only listed, never scored: a covered camera or a dark room looks the same.
            self.store.add_events(
                self.session_id, [("camera_still", f"no new picture for {MAX_GAP:.0f} s")]
            )
        return False

    def process(self, obs: Observation, events: Sequence[Event] = ()) -> None:
        """Analyse one step, then store its events, score and flag changes (inside ``turn``)."""
        # The page sends events again when a reply is lost; they must not count twice.
        events = [e for e in events if e.number is None or e.number not in self._seen]
        obs.events += [e.type for e in events]
        now, tick = time.time(), time.monotonic()
        silence = tick - self._steps[-1] if self._steps else 0.0
        if silence > MAX_GAP:
            self._start_over()
            # Pauses are no evidence, but whoever makes them on purpose must not go unseen.
            self.store.add_events(self.session_id, [("no_samples", f"for {silence:.0f} s")])
        self._steps.append(tick)
        while self.pending:
            obs.events.append(self.pending.popleft())
        row = self.extractor.step(obs)
        self.features.append(row)
        self.frames.append(thumbnail(obs.frame))
        pad = WINDOW - len(self.features)
        window = np.stack([self.features[0]] * pad + list(self.features))[None]
        images = np.stack([self.frames[0]] * pad + list(self.frames))[None]
        proba = self.scorer.predict_proba(window, images)[0]

        opened = self.engine.update(proba, row)
        if opened is not None:
            start = now - (tick - self._steps[opened.start - self.engine.step_index - 1])
            row_id = self.store.add_flag(
                self.session_id, start, now, opened.label, opened.peak, opened.reasons
            )
            self._flag = (opened, row_id)
        elif self._flag is not None:
            if self.engine.active is None:
                self._flag = None
            else:
                self.store.extend_flag(self._flag[1], now, self._flag[0].peak)
        self.store.add_point(
            self.session_id, now, self.engine.smoothed, CLASSES[int(proba.argmax())],
            new_picture=self._is_new(obs.frame, silence),
        )
        if events:
            self.store_events(events)
            self._seen.extend(e.number for e in events if e.number is not None)


class LiveSessions:
    """Bounded registry; the least recently used session is dropped first."""

    def __init__(self, store: Store, scorer, detector, faces, limit: int = 200):
        self.store, self.scorer, self.limit = store, Locked(scorer), limit
        self.detector = Locked(detector) if detector else None
        self.faces = Locked(faces) if faces else None
        self._items: OrderedDict[str, LiveSession] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, session_id: str, threshold: float) -> LiveSession:
        with self._lock:
            if session_id not in self._items:
                self._items[session_id] = LiveSession(
                    session_id, self.store, self.scorer, self.detector, self.faces, threshold
                )
                while len(self._items) > self.limit:
                    self._items.popitem(last=False)
            self._items.move_to_end(session_id)
            return self._items[session_id]

    def drop(self, session_id: str) -> None:
        with self._lock:
            self._items.pop(session_id, None)

    def set_threshold(self, value: float) -> None:
        with self._lock:
            items = list(self._items.values())
        for item in items:  # no session lock: the engine reads its settings once per step
            item.engine.set_threshold(value)
