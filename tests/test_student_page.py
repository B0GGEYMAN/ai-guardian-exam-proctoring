"""Runs the exam page's script in Node with a stand-in browser. Skipped without Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import ai_guardian.server
from ai_guardian.pipeline import FEATURES, FeatureExtractor, Observation

SCRIPT = Path(ai_guardian.server.__file__).parent / "static" / "student.js"
STAND_IN = """
const fs = require("fs"), vm = require("vm");
const element = () => ({ addEventListener() {}, prepend() {} });
const received = [];
const page = {
  FormData, received, wait: (ms) => new Promise((done) => setTimeout(done, ms)),
  online: true, hang: false,
  AbortSignal: { timeout: (ms) => AbortSignal.timeout(ms / 1000) }, // speeds the clock up
  window: element(),
  document: { ...element(), getElementById: element, createElement: element },
  fetch: async (url, { body, signal }) => {
    received.push(JSON.parse(body.get("events")));
    if (page.hang) await new Promise((_, fail) => signal?.addEventListener("abort", fail));
    if (!page.online) throw new Error("network down");
    return { ok: true, json: async () => ({}) };
  },
};
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
vm.runInContext(`session = { session_id: "s", token: "t" }; ${process.argv[2]}`, page)
  .then(() => console.log(JSON.stringify(received)));
"""


def run_page(steps: str) -> list[list[dict]]:
    """Event batches that reached the server while ``steps`` ran in the page."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    command = [node, "-e", STAND_IN, str(SCRIPT), f"(async () => {{ {steps} }})()"]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def test_after_a_long_outage_the_server_knows_the_student_is_back():
    """The queue is bounded; when it is full, the oldest events must go, not the latest."""
    batches = run_page("""
        online = false;
        for (let i = 0; i < 20; i++) {
          for (const type of ["blur", "tab_hidden", "tab_visible", "focus"]) log(type);
          await sendSample(null);
        }
        online = true;
        await sendSample(null);
    """)
    assert len(batches[-1]) <= 50
    extractor = FeatureExtractor()
    extractor.step(Observation(events=[e["type"] for e in batches[-1]]))
    assert extractor.step(Observation())[FEATURES.index("tab_hidden")] == 0


def test_an_event_keeps_its_number_when_it_is_sent_again():
    first, again = run_page("""
        log("paste");
        online = false;
        await sendSample(null);
        online = true;
        log("blur");
        await sendSample(null);
    """)
    assert first == [{"type": "paste", "number": 1}]
    assert again == [*first, {"type": "blur", "number": 2}]


def test_a_request_that_never_ends_does_not_stop_the_monitoring():
    batches = run_page("""
        hang = true;
        const stuck = sendSample(null);
        await Promise.race([stuck, wait(1000)]);
        hang = false;
        await sendSample(null);
    """)
    assert len(batches) == 2
