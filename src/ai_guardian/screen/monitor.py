"""Watch running processes and the active window against a blocklist.

Only names that match the blocklist are ever reported; the full process list
and unmatched window titles never leave this module.
"""

from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Blocklist:
    processes: tuple[str, ...]
    window_titles: tuple[str, ...]

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Blocklist":
        """Read a YAML blocklist; without a path use the packaged default."""
        source = Path(path) if path else resources.files("ai_guardian.data") / "blocklist.yml"
        raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError("blocklist must be a mapping")
        lists = []
        for key in ("processes", "window_titles"):
            items = raw.get(key) or []
            if not isinstance(items, list) or not all(isinstance(x, str) for x in items):
                raise ValueError(f"blocklist '{key}' must be a list of strings")
            lists.append(tuple(x.strip().lower() for x in items if x.strip()))
        return cls(*lists)

    def match_process(self, name: str) -> str | None:
        """Exact match on the executable name, ignoring case and '.exe'."""
        name = name.lower().removesuffix(".exe")
        return next((p for p in self.processes if p.removesuffix(".exe") == name), None)

    def match_title(self, title: str) -> str | None:
        """Whole-word match inside a window title."""
        title = title.lower()
        return next(
            (t for t in self.window_titles if re.search(rf"(?<!\w){re.escape(t)}(?!\w)", title)),
            None,
        )


def _run(*command: str) -> str:
    result = subprocess.run(command, capture_output=True, text=True, timeout=2)
    return result.stdout.strip() if result.returncode == 0 else ""


def active_window() -> str | None:
    """Title of the focused window, or None when the platform cannot tell us."""
    try:
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            handle = user32.GetForegroundWindow()
            buffer = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(handle, buffer, 512)
            return buffer.value or None
        if sys.platform == "darwin":
            script = (
                'tell application "System Events" to get name of '
                "first application process whose frontmost is true"
            )
            return _run("osascript", "-e", script) or None
        if shutil.which("xdotool"):
            return _run("xdotool", "getactivewindow", "getwindowname") or None
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def running_processes() -> set[str]:
    try:
        import psutil
    except ImportError as exc:
        raise RuntimeError("Process watching needs psutil: pip install psutil") from exc
    return {p.info["name"] for p in psutil.process_iter(["name"]) if p.info["name"]}


class AppMonitor:
    """Turn process and window state into events when something changes."""

    def __init__(self, blocklist: Blocklist, processes=running_processes, window=active_window):
        self.blocklist, self._processes, self._window = blocklist, processes, window
        self._last_window: str | None = None
        self._last_blocked: frozenset[str] = frozenset()

    def poll(self) -> list[dict[str, str]]:
        """Return new events: ``window_change``, ``blocked_app``, ``app_clear``."""
        events = []
        title = self._window()
        if title and self._last_window and title != self._last_window:
            events.append({"type": "window_change", "detail": ""})
        self._last_window = title or self._last_window

        matches = {self.blocklist.match_process(p) for p in self._processes()}
        if title:
            matches.add(self.blocklist.match_title(title))
        blocked = frozenset(m for m in matches if m)
        events += [
            {"type": "blocked_app", "detail": name} for name in sorted(blocked - self._last_blocked)
        ]
        if self._last_blocked and not blocked:
            events.append({"type": "app_clear", "detail": ""})
        self._last_blocked = blocked
        return events
