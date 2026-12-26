"""SQLite storage. Holds scores, events and flags; never images or audio."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import unicodedata
from contextlib import contextmanager, suppress
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS students (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL, code_hash TEXT NOT NULL,
    added_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE,
    token_hash TEXT NOT NULL,
    consent_at REAL NOT NULL, started_at REAL NOT NULL, last_seen REAL NOT NULL, ended_at REAL,
    student_name TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts REAL NOT NULL, type TEXT NOT NULL, detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS timeline (
    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    ts REAL NOT NULL, risk REAL NOT NULL, label TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS flags (
    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_ts REAL NOT NULL, end_ts REAL NOT NULL, label TEXT NOT NULL, confidence REAL NOT NULL,
    reasons TEXT NOT NULL, review TEXT NOT NULL DEFAULT 'pending', note TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS gaps (
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    start_ts REAL NOT NULL, end_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS events_session ON events(session_id, ts);
CREATE INDEX IF NOT EXISTS timeline_session ON timeline(session_id, ts);
CREATE INDEX IF NOT EXISTS flags_session ON flags(session_id, start_ts);
CREATE INDEX IF NOT EXISTS gaps_session ON gaps(session_id);
"""

EVENTS_SHOWN = 50  # of each type; proctor.js names this number too
SHORT_GAP = 5.0  # seconds without a new camera picture that are not worth counting
# A new check-in within this time continues the same exam; a session without a sample for
# longer is over.
SAME_EXAM = 6 * 3600.0


def digest(secret: str) -> str:
    """Hash for random, high-entropy secrets (not suitable for human passwords)."""
    return hashlib.sha256(secret.encode()).hexdigest()


def plain_code(text: str) -> str:
    """Access code without the spaces, hyphens and capitals that people add when they type."""
    return "".join(c for c in text.lower() if c.isalnum())


def plain(text: str) -> str:
    """Form for comparing names: accents composed, spacing and case ignored."""
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Readable by the owner only; SQLite gives new side files the same mode. The mode of
        # a file made by an older version, or beside it, has to be changed.
        Path(path).touch(mode=0o600)
        for name in (self.path, f"{self.path}-wal", f"{self.path}-shm"):
            with suppress(OSError):  # no such file, not ours, or a disk without modes
                os.chmod(name, 0o600)
        with self._db() as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
            db.execute("BEGIN IMMEDIATE")  # one program at a time, and all of it or nothing
            self._upgrade(db)

    @staticmethod
    def _upgrade(db: sqlite3.Connection) -> None:
        """Add what a database from an older version lacks; missing tables are made by SCHEMA."""
        if "student_name" not in [c["name"] for c in db.execute("PRAGMA table_info(sessions)")]:
            db.execute("ALTER TABLE sessions ADD COLUMN student_name TEXT NOT NULL DEFAULT ''")
            db.execute(
                "UPDATE sessions SET student_name=COALESCE("  # a student may be gone from the roster
                "(SELECT name FROM students WHERE id=sessions.student_id), student_id)"
            )

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def _rows(self, sql: str, *args) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute(sql, args)]

    # students
    def add_student(self, student_id: str, name: str, email: str) -> str:
        """Create or update a student; return a new access code (stored hashed)."""
        code = secrets.token_hex(8)
        with self._db() as db:
            db.execute(
                "INSERT INTO students VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "name=excluded.name, email=excluded.email, code_hash=excluded.code_hash, "
                "added_at=excluded.added_at",
                (student_id, name, email, digest(code), time.time()),
            )
        return code

    def check_student(self, student_id: str, name: str, email: str, code: str) -> bool:
        rows = self._rows("SELECT * FROM students WHERE id=?", student_id)
        expected = rows[0]["code_hash"] if rows else digest("")
        valid = hmac.compare_digest(expected, digest(plain_code(code)))
        return bool(
            valid and rows
            and plain(rows[0]["name"]) == plain(name)
            and plain(rows[0]["email"]) == plain(email)
        )

    # sessions
    def open_session(self, student_id: str) -> tuple[str, str]:
        """End the student's earlier sessions and start one: (id, bearer token).

        The session keeps its own copy of the name, so that a later edit of the roster does
        not rename old evidence. The time since the student was last seen counts on, or
        ending a session and checking in again would hide it.
        """
        session_id, token, now = secrets.token_hex(8), secrets.token_urlsafe(32), time.time()
        with self._db() as db:
            last_seen = db.execute(
                "SELECT MAX(last_seen) FROM sessions WHERE student_id=? AND last_seen > ?",
                (student_id, now - SAME_EXAM),
            ).fetchone()[0]
            db.execute(
                "UPDATE sessions SET ended_at=? WHERE student_id=? AND ended_at IS NULL",
                (now, student_id),
            )
            db.execute(
                "INSERT INTO sessions "
                "SELECT ?, id, ?, ?, ?, ?, NULL, name FROM students WHERE id=?",
                (session_id, digest(token), now, now, last_seen or now, student_id),
            )
        return session_id, token

    def session_active(self, session_id: str, token: str) -> bool:
        # Not last_seen: a session with a stopped camera still sends samples.
        rows = self._rows(
            "SELECT token_hash, ended_at, MAX(started_at, COALESCE("
            "(SELECT MAX(ts) FROM timeline WHERE session_id=sessions.id), 0)) AS last_sample "
            "FROM sessions WHERE id=?", session_id,
        )
        expected = rows[0]["token_hash"] if rows else digest("")
        valid = hmac.compare_digest(expected, digest(token))
        return bool(
            valid and rows and rows[0]["ended_at"] is None
            and time.time() - rows[0]["last_sample"] < SAME_EXAM
        )

    def end_session(self, session_id: str) -> None:
        with self._db() as db:
            db.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))

    def sessions(self) -> list[dict]:
        """Sessions running in the last minute, then all with a flag to review, then the newest.

        Closing the tab does not end a session, so "not ended" does not mean "running". A
        session whose camera has stopped still runs: it is not seen, but it has new scores.
        """
        return self._rows(
            "SELECT s.id, s.student_id, s.student_name AS name, s.started_at, s.last_seen, "
            "s.ended_at, "
            "(SELECT COUNT(*) FROM flags f WHERE f.session_id=s.id) AS flags, "
            "(SELECT COUNT(*) FROM flags f WHERE f.session_id=s.id AND f.review='pending') "
            "AS pending, "
            "(SELECT COUNT(*) FROM gaps g WHERE g.session_id=s.id) AS gaps, "
            "(SELECT COALESCE(SUM(end_ts - start_ts), 0) FROM gaps g WHERE g.session_id=s.id) "
            "AS unseen, "
            "(SELECT risk FROM timeline r WHERE r.session_id=s.id ORDER BY ts DESC LIMIT 1) AS risk "
            "FROM sessions s "
            "ORDER BY s.ended_at IS NULL AND MAX(s.last_seen, COALESCE("
            "(SELECT MAX(ts) FROM timeline r WHERE r.session_id=s.id), 0)) > ? DESC, "
            "pending > 0 DESC, "
            "s.started_at DESC LIMIT 200 + "
            "(SELECT COUNT(DISTINCT session_id) FROM flags WHERE review='pending')",
            time.time() - 60,
        )

    def session_detail(self, session_id: str, points: int = 600) -> dict | None:
        rows = self._rows(
            "SELECT id, student_id, student_name AS name, started_at, last_seen, ended_at "
            "FROM sessions WHERE id=?", session_id,
        )
        if not rows:
            return None
        timeline = self._rows(
            "SELECT ts, risk, label FROM timeline WHERE session_id=? ORDER BY ts DESC LIMIT ?",
            session_id, points,
        )
        return {
            **rows[0], "timeline": timeline[::-1],
            "events": self.events(session_id), "events_cut": self.events_cut(session_id),
            "flags": self.flags(session_id),
        }

    def delete_session(self, session_id: str) -> bool:
        with self._db() as db:
            return db.execute("DELETE FROM sessions WHERE id=?", (session_id,)).rowcount > 0

    def purge(self, days: float) -> int:
        """Delete old sessions with all their records, then students left without any."""
        cutoff = time.time() - days * 86400
        with self._db() as db:
            removed = db.execute("DELETE FROM sessions WHERE last_seen < ?", (cutoff,)).rowcount
            db.execute(
                "DELETE FROM students WHERE added_at < ? "
                "AND id NOT IN (SELECT student_id FROM sessions)",
                (cutoff,),
            )
        return removed

    # signals
    def add_events(self, session_id: str, events: list[tuple[str, str]]) -> None:
        now = time.time()
        with self._db() as db:
            db.executemany(
                "INSERT INTO events (session_id, ts, type, detail) VALUES (?,?,?,?)",
                [(session_id, now, kind, detail) for kind, detail in events],
            )

    def events_cut(self, session_id: str) -> dict[str, int]:
        """How many events there are of each type that has more than are shown."""
        rows = self._rows(
            "SELECT type, COUNT(*) AS total FROM events WHERE session_id=? "
            "GROUP BY type HAVING total > ?", session_id, EVENTS_SHOWN,
        )
        return {r["type"]: r["total"] for r in rows}

    def events(self, session_id: str, limit: int = EVENTS_SHOWN) -> list[dict]:
        """The latest events of each type, so that many of one cannot push out another."""
        return self._rows(
            "SELECT ts, type, detail FROM (SELECT *, ROW_NUMBER() OVER "
            "(PARTITION BY type ORDER BY id DESC) AS newest FROM events WHERE session_id=?) "
            "WHERE newest <= ? ORDER BY id DESC",
            session_id, limit,
        )

    def add_point(self, session_id: str, ts: float, risk: float, label: str,
                  new_picture: bool) -> None:
        """Store one score. Only a new camera picture counts as having seen the student."""
        with self._db() as db:
            db.execute(
                "INSERT INTO timeline (session_id, ts, risk, label) VALUES (?,?,?,?)",
                (session_id, ts, risk, label),
            )
            if new_picture:
                db.execute(
                    "INSERT INTO gaps SELECT id, last_seen, ?1 FROM sessions "
                    "WHERE id=?2 AND ?1 - last_seen > ?3", (ts, session_id, SHORT_GAP),
                )
                db.execute("UPDATE sessions SET last_seen=? WHERE id=?", (ts, session_id))

    # flags
    def add_flag(self, session_id: str, start: float, end: float, label: str, confidence: float,
                 reasons: list[str]) -> int:
        with self._db() as db:
            return db.execute(
                "INSERT INTO flags (session_id, start_ts, end_ts, label, confidence, reasons) "
                "VALUES (?,?,?,?,?,?)",
                (session_id, start, end, label, confidence, json.dumps(reasons)),
            ).lastrowid

    def extend_flag(self, flag_id: int, end: float, confidence: float) -> None:
        with self._db() as db:
            db.execute(
                "UPDATE flags SET end_ts=?, confidence=? WHERE id=?", (end, confidence, flag_id)
            )

    def flags(self, session_id: str | None = None, limit: int = 200) -> list[dict]:
        rows = self._rows(
            "SELECT f.*, s.student_id FROM flags f JOIN sessions s ON s.id=f.session_id "
            "WHERE ?1 IS NULL OR f.session_id=?1 ORDER BY f.id DESC LIMIT ?2", session_id, limit,
        )
        return [{**r, "reasons": json.loads(r["reasons"])} for r in rows]

    def review_flag(self, flag_id: int, review: str, note: str) -> bool:
        with self._db() as db:
            return db.execute(
                "UPDATE flags SET review=?, note=? WHERE id=?", (review, note, flag_id)
            ).rowcount > 0

    # settings
    def new_proctor_token(self) -> str:
        """Replace the proctor token; return the new one (stored hashed)."""
        token = secrets.token_urlsafe(32)
        with self._db() as db:
            db.execute(
                "INSERT OR REPLACE INTO settings VALUES ('proctor_token', ?)", (digest(token),)
            )
        return token

    def has_proctor_token(self) -> bool:
        return bool(self._rows("SELECT 1 FROM settings WHERE key='proctor_token'"))

    def check_proctor_token(self, token: str) -> bool:
        rows = self._rows("SELECT value FROM settings WHERE key='proctor_token'")
        return bool(rows) and hmac.compare_digest(rows[0]["value"], digest(token))

    def threshold(self, default: float) -> float:
        rows = self._rows("SELECT value FROM settings WHERE key='threshold'")
        return float(rows[0]["value"]) if rows else default

    def set_threshold(self, value: float) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO settings VALUES ('threshold', ?)", (str(value),))
