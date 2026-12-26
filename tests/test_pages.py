"""Runs the scripts of both web pages in Node with a stand-in browser. Skipped without Node."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

import ai_guardian.server
from ai_guardian.pipeline import FEATURES, FeatureExtractor, Observation
from ai_guardian.server.live import MAX_GAP

STATIC = Path(ai_guardian.server.__file__).parent / "static"
LOAD = """
const fs = require("fs"), vm = require("vm");
vm.createContext(page);
vm.runInContext(fs.readFileSync(process.argv[1], "utf8"), page);
vm.runInContext(`(async () => { ${process.argv[2]} })()`, page)
  .then((result) => console.log(JSON.stringify(result)));
"""
STUDENT = """
const element = () => ({ addEventListener(type, action) { this["on" + type] = action; }, prepend() {} });
const received = [], made = {};
const video = () => {
  const track = { readyState: "live" };
  return { ...element(), track, srcObject: { getVideoTracks: () => [track] } };
};
made.preview = video();
// Reads the form as the browser would: the fields that the student has filled in.
class Form extends FormData {
  constructor(form) { super(); for (const [k, v] of Object.entries(form ?? {})) this.set(k, v); }
}
const media = (kinds) => ({ getVideoTracks: () => [{ readyState: "live" }],
  getAudioTracks: () => kinds.includes("audio") ? [page.sound] : [], getTracks: () => [] });
class Sound {
  audioWorklet = { addModule: async () => {} };
  createMediaStreamSource(stream) {
    if (!stream.getAudioTracks().length) throw new Error("no audio track"); // as browsers do
    return { connect() {} };
  }
}
const page = {
  clearInterval, setInterval() {}, received, video, checkIns: 0, hasMicrophone: true, sound: { readyState: "live" },
  FormData: Form, AudioContext: Sound, AudioWorkletNode: class { port = {}; },
  navigator: { mediaDevices: { getUserMedia: async (wanted) => {
    if (wanted.audio && !page.hasMicrophone) throw new Error("Requested device not found");
    return media(Object.keys(wanted));
  } }, clipboard: { writeText: async (text) => { page.copied = text; } } },
  location: { origin: "https://exam.example.edu" }, wait: (ms) => new Promise((done) => setTimeout(done, ms)),
  online: true, hang: false, refuse: 0, answer: {},
  // Speeds the clock up. An old browser has no AbortSignal.timeout.
  AbortSignal: {}, AbortController, clearTimeout,
  setTimeout: (action, ms) => { page.patience = ms; return setTimeout(action, ms / 1000); },
  window: element(),
  document: { ...element(), getElementById: (id) => made[id] ??= element(), createElement: element },
  fetch: async (url, { body, signal }) => {
    if (url === "/verify_student") {
      page.checkIns++;
      return { ok: true, json: async () => ({ session_id: "s", token: "t" }) };
    }
    received.push(JSON.parse(body.get("events")));
    if (page.hang) await new Promise((_, fail) => signal?.addEventListener("abort", fail));
    if (!page.online) throw new Error("network down");
    return { ok: !page.refuse, status: page.refuse, json: async () => page.answer };
  },
};
"""
PROCTOR = """
const made = {};
const element = () => ({
  append() {}, replaceChildren() {}, addEventListener() {}, setAttribute() {},
  contains: () => false, clientWidth: 300,
});
const session = (id) => ({ id, student_id: id, name: id, started_at: 0, last_seen: 0,
  ended_at: null, flags: 0, pending: 0, risk: 0, timeline: [], events: [], events_cut: {} });
const waiting = {};
const page = {
  sessionStorage: { getItem: () => "", setItem() {} },
  document: { createElement: element, createElementNS: element,
    getElementById: (id) => made[id] ??= element() },
  answer: (id) => waiting[id]({ ...session(id), flags: [] }),
  asked: async (id) => { while (!waiting[id]) await new Promise((done) => setTimeout(done, 1)); },
  fetch: async (url) => {
    const id = url.split("/").pop();
    const data = id === "overview"
      ? { now: 0, threshold: 0.6, signals: {}, sessions: [session("A"), session("B")] }
      : await new Promise((done) => { waiting[id] = done; });
    return { ok: true, json: async () => data };
  },
};
"""


def run_page(script: str, browser: str, steps: str):
    """Load a page script into a stand-in browser and return what ``steps`` returns."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs Node.js")
    command = [node, "-e", browser + LOAD, str(STATIC / script), steps]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def run_student(steps: str, result: str = "received"):
    """Run ``steps`` in a started session; by default return the event batches that left the page."""
    begin = 'session = { session_id: "s", token: "t" };'
    return run_page("student.js", STUDENT, f"{begin} {steps}; return {result};")


def test_after_a_long_outage_the_server_knows_the_student_is_back():
    """The queue is bounded; when it is full, the oldest events must go, not the latest."""
    batches = run_student("""
        online = false;
        for (let i = 0; i < 20; i++) {
          for (const type of ["blur", "tab_hidden", "tab_visible", "focus"]) log(type);
          await sendSample();
        }
        online = true;
        await sendSample();
    """)
    assert len(batches[-1]) <= 50
    extractor = FeatureExtractor()
    extractor.step(Observation(events=[e["type"] for e in batches[-1]]))
    assert extractor.step(Observation())[FEATURES.index("tab_hidden")] == 0


def test_an_event_keeps_its_number_when_it_is_sent_again():
    first, again = run_student("""
        log("paste");
        online = false;
        await sendSample();
        online = true;
        log("blur");
        await sendSample();
    """)
    assert first == [{"type": "paste", "number": 1}]
    assert again == [*first, {"type": "blur", "number": 2}]


def test_a_request_that_never_ends_does_not_stop_the_monitoring():
    batches = run_student("""
        hang = true;
        const stuck = sendSample();
        await Promise.race([stuck, wait(1000)]);
        hang = false;
        await sendSample();
    """)
    assert len(batches) == 2


@pytest.mark.parametrize("setup,events", [
    ("", []),
    ("hasMicrophone = false", ["no_microphone"]),
    ("AudioWorkletNode = undefined", ["no_sound"]),  # the microphone is there, the browser is old
])
def test_a_laptop_without_a_microphone_can_check_in(setup, events):
    check_ins, batches = run_page("student.js", STUDENT, f"""
        {setup};
        await $("studentForm").onsubmit({{ preventDefault() {{}}, target: {{ consent: "on" }} }});
        await sendSample();
        return [checkIns, received];
    """)
    assert check_ins == 1
    assert [e["type"] for e in batches[0]] == events


def test_a_microphone_that_is_lost_during_the_exam_is_reported_once():
    batches, message = run_page("student.js", STUDENT, """
        await $("studentForm").onsubmit({ preventDefault() {}, target: { consent: "on" } });
        await sendSample();
        sound.readyState = "ended";
        for (let i = 0; i < 3; i++) await sendSample();
        return [received, $("message").textContent];
    """)
    assert [[e["type"] for e in batch] for batch in batches] == [[], ["no_microphone"], [], []]
    assert "microphone has stopped" in message


def test_the_agent_command_comes_without_the_token_and_the_page_never_shows_it():
    command, token, texts = run_page("student.js", STUDENT, """
        session = { session_id: "5e55", token: "s3cret" };
        const read = async (id) => { await $(id).onclick(); return copied; };
        const command = await read("copyCommand"), token = await read("copyToken");
        return [command, token, $("copied").textContent + $("message").textContent];
    """)
    assert command == "ai-guardian agent --server https://exam.example.edu --session 5e55"
    assert token == "s3cret" and "s3cret" not in texts


def test_a_slow_upload_is_finished_before_the_page_or_the_server_gives_up():
    seconds = run_student("await sendSample()", "patience") / 1000
    sample = 2 * 48_000 * 2 + 35_000  # bytes: the page keeps up to 2 s of sound, plus an image
    assert seconds > sample * 8 / 95_000  # a line with 95 kbit/s
    assert seconds + 2 < MAX_GAP  # one lost request is not an outage


def test_a_stopped_camera_ends_the_monitoring_and_tells_the_student():
    """The page used to send the last picture for ever and say "Monitoring is on"."""
    sent, message, checkin, exam = run_student("""
        await sendSample();
        $("preview").track.readyState = "ended";
        await sendSample();
        await sendSample();
    """, '[received.length, $("message").textContent, $("checkin").hidden, $("exam").hidden]')
    assert sent == 1
    assert "camera has stopped" in message and "Start again" in message
    assert (checkin, exam) == (False, True)


def test_the_student_is_told_that_the_camera_sends_no_new_picture():
    texts = run_page("student.js", STUDENT, """
        session = { session_id: "s", token: "t" };
        const texts = [];
        for (const camera_still of [false, true, false]) {
          answer = { status: "ok", camera_still };
          await sendSample();
          texts.push($("status").textContent);
        }
        return texts;
    """)
    assert texts[0] == texts[2] == "Monitoring is on"
    assert "Your camera sends no new picture" in texts[1]


def test_a_late_answer_for_the_old_session_does_not_end_the_new_one():
    """After the camera came back, the old session is over and its last sample gets a 401."""
    status = run_student("""
        refuse = 401;
        const old = sendSample();
        session = { session_id: "new", token: "t" };
        await old;
    """, "session?.session_id ?? null")
    assert status == "new"


def test_the_student_is_told_when_the_screen_share_ends():
    before, message, after = run_student("""
        screenVideo = video();
        await sendSample();
        const before = screenVideo !== null;
        screenVideo.track.readyState = "ended";
        await sendSample();
    """, '[before, $("message").textContent, screenVideo]')
    assert before and after is None
    assert "Screen sharing has stopped" in message


def test_the_session_list_shows_the_time_not_seen():
    texts = run_page("proctor.js", PROCTOR, """
        const at = (values) => status({ last_seen: 100, ended_at: null, gaps: 0, unseen: 0, ...values }, 102);
        return [at({}), at({ gaps: 20, unseen: 589.7 }), at({ last_seen: 60, gaps: 1, unseen: 7 }),
          at({ ended_at: 101 }), at({ ended_at: 700 }), at({ gaps: 1, unseen: 10802 })];
    """)
    assert texts == [
        "live", "live, not seen 590 s in 20 pauses",
        "no new picture for 42 s, not seen 7 s in 1 pause",
        "ended", "ended 10 min after the last picture", "live, not seen 180 min in 1 pause",
    ]


def test_the_proctor_is_told_when_the_event_list_is_cut():
    texts = run_page("proctor.js", PROCTOR, """
        return [cutNote({}), cutNote({ tab_hidden: 60, paste: 320 })];
    """)
    assert texts == ["", "Only the latest 50 of each type are listed. In all: 60 tab hidden, 320 paste."]


def test_a_late_answer_does_not_show_another_student_than_the_selected_one():
    """The delete button acts on the selected session, so the page must show that one."""
    title = run_page("proctor.js", PROCTOR, """
        selected = "A";
        const first = refresh();
        await asked("A");
        selected = "B";
        const second = refresh();
        await asked("B");
        answer("B");
        await second;
        answer("A");
        await first;
        return $("detailTitle").textContent;
    """)
    assert title == "B (B)"
