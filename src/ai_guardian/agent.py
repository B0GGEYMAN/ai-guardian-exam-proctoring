"""Optional desktop agent: reports blocklisted apps to a running exam session."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit

from .screen import AppMonitor, Blocklist


def post_events(server: str, session_id: str, token: str, events: list[dict]) -> None:
    request = urllib.request.Request(
        f"{server.rstrip('/')}/api/sessions/{session_id}/events",
        data=json.dumps({"events": events}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        response.read()


def run_agent(server: str, session_id: str, token: str, blocklist: str | None = None,
              interval: float = 2.0) -> None:
    """Poll until the session ends. Unsent events are kept for the next attempt."""
    parts = urlsplit(server)
    if parts.scheme != "https" and parts.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("use https:// for a server on another machine")
    monitor = AppMonitor(Blocklist.load(blocklist))
    # An earlier run may have stopped while a blocked app was open; start from a clean state.
    unsent = [{"type": "app_clear", "detail": ""}]
    while True:
        unsent = (unsent + monitor.poll())[-50:]
        if unsent:
            try:
                post_events(server, session_id, token, unsent)
                unsent = []
            except urllib.error.HTTPError as exc:
                if exc.code == 401:
                    print("Token not accepted, or the session has ended.")
                    return
                print(f"server refused events: {exc}")
            except OSError as exc:
                print(f"cannot reach the server, will retry: {exc}")
        time.sleep(interval)
