const $ = (id) => document.getElementById(id);
const STEP_MS = 500, MAX_QUEUE = 50;
// A dead connection must not block the next sample for ever, but a slow line needs up to
// 20 s for one. Stay below MAX_GAP in live.py, after which the server starts over.
const PATIENCE_MS = 25000;
let session = null, busy = false, timer = null, audioContext = null;
let screenVideo = null, microphone = null; // null when not used
let queue = [], eventNumber = 0, pcm = [], pcmLength = 0;
const streams = [];

const say = (text) => { $("message").textContent = text; };

async function api(path, options = {}) {
  const request = new AbortController(); // browsers from before 2022 lack AbortSignal.timeout
  const timeout = setTimeout(() => request.abort(new Error("no answer")), PATIENCE_MS);
  try {
    const response = await fetch(`/api/sessions/${session.session_id}${path}`, {
      ...options, headers: { Authorization: `Bearer ${session.token}`, ...options.headers },
      signal: request.signal,
    });
    if (!response.ok) {
      const error = new Error((await response.json().catch(() => ({}))).message || response.statusText);
      error.status = response.status;
      throw error;
    }
    return await response.json();
  } finally {
    clearTimeout(timeout);
  }
}

function log(type) {
  if (!session) return;
  // When the queue is full, the latest events must stay: they say that the student is back.
  queue = [...queue, { type, number: ++eventNumber }].slice(-MAX_QUEUE);
  const item = document.createElement("li");
  item.textContent = `${new Date().toLocaleTimeString()}: ${type.replaceAll("_", " ")}`;
  $("events").prepend(item);
}

document.addEventListener("visibilitychange", () => log(document.hidden ? "tab_hidden" : "tab_visible"));
window.addEventListener("blur", () => log("blur"));
window.addEventListener("focus", () => log("focus"));
document.addEventListener("paste", () => log("paste"));
document.addEventListener("fullscreenchange", () =>
  log(document.fullscreenElement ? "fullscreen_enter" : "fullscreen_exit"));

// An exam does not need sound, so a laptop without a microphone can take part.
function openCamera() {
  const devices = navigator.mediaDevices, video = { width: 640, height: 480 };
  return devices.getUserMedia({ video, audio: true }).catch(() => devices.getUserMedia({ video }));
}

async function startAudio(stream) {
  audioContext = new AudioContext();
  await audioContext.audioWorklet.addModule("/static/pcm-worklet.js");
  const tap = new AudioWorkletNode(audioContext, "pcm-tap", { numberOfOutputs: 0 });
  tap.port.onmessage = ({ data }) => {
    pcm.push(data);
    pcmLength += data.length;
    while (pcmLength > audioContext.sampleRate * 2) pcmLength -= pcm.shift().length;
  };
  audioContext.createMediaStreamSource(stream).connect(tap);
}

function takeAudio() {
  const out = new Int16Array(pcmLength);
  let at = 0;
  for (const block of pcm) for (const v of block) out[at++] = Math.max(-1, Math.min(1, v)) * 32767;
  pcm = []; pcmLength = 0;
  return out;
}

function jpeg(video, width) {
  if (!video.videoWidth) return Promise.resolve(null);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = Math.round(width * video.videoHeight / video.videoWidth);
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.75));
}

// A stopped camera leaves its last picture in the video element, so ask the camera itself.
const hasEnded = (video) => video.srcObject.getVideoTracks()[0].readyState === "ended";

async function sendSample() {
  if (!session) return;
  if (hasEnded($("preview"))) {
    stop("Your camera has stopped, and so has the monitoring. Connect the camera and press Start again.");
    $("checkin").hidden = false;
    return;
  }
  if (screenVideo && hasEnded(screenVideo)) {
    screenVideo = null;
    say("Screen sharing has stopped. The rest of the monitoring goes on.");
  }
  if (microphone?.readyState === "ended") {
    microphone = null;
    log("no_microphone");
    say("Your microphone has stopped. The monitoring goes on without sound.");
  }
  if (busy) return;
  busy = true;
  const current = session;
  const events = queue.splice(0);
  try {
    const form = new FormData();
    const frame = await jpeg($("preview"), 480);
    if (frame) form.append("frame", frame, "frame.jpg");
    const screen = screenVideo ? await jpeg(screenVideo, 480) : null;
    if (screen) form.append("screen", screen, "screen.jpg");
    const audio = takeAudio();
    if (audio.length) {
      form.append("audio", new Blob([audio]), "audio.pcm");
      form.append("sample_rate", audioContext.sampleRate);
    }
    form.append("events", JSON.stringify(events));
    const { camera_still } = await api("/sample", { method: "POST", body: form });
    $("status").textContent = camera_still
      ? "Your camera sends no new picture. Check that it is not covered and that there is light."
      : "Monitoring is on";
  } catch (error) {
    if (error.status === 401 && session === current) return stop("This session has ended. Reload the page to check in again.");
    queue = [...events, ...queue].slice(-MAX_QUEUE); // keep events for the next try
    if (error.status !== 429) $("status").textContent = `Connection problem, retrying (${error.message})`;
  } finally {
    busy = false;
  }
}

function stop(text) {
  clearInterval(timer);
  session = null;
  streams.forEach((s) => s.getTracks().forEach((t) => t.stop()));
  audioContext?.close();
  $("exam").hidden = true;
  say(text);
}

$("studentForm").addEventListener("submit", async (event) => {
  event.preventDefault();
  say("");
  const fields = Object.fromEntries(new FormData(event.target));
  const shareScreen = Boolean(fields.share_screen);
  try {
    // Ask for devices first, so that no session exists without a working camera.
    const camera = await openCamera();
    streams.push(camera);
    screenVideo = null;
    if (shareScreen) {
      const screen = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 5 } });
      streams.push(screen);
      screenVideo = Object.assign(document.createElement("video"), { srcObject: screen, muted: true });
      await screenVideo.play();
    }
    const response = await fetch("/verify_student", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...fields, consent: fields.consent === "on" }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message);
    session = result;
    $("preview").srcObject = camera;
    $("checkin").hidden = true;
    $("exam").hidden = false;
    microphone = camera.getAudioTracks()[0];
    // Fails without a microphone, and in browsers without AudioWorklet.
    await startAudio(camera).catch(() => log(microphone ? "no_sound" : "no_microphone"));
    timer = setInterval(sendSample, STEP_MS);
  } catch (error) {
    if (session) await api("/end", { method: "POST" }).catch(() => {});
    streams.splice(0).forEach((s) => s.getTracks().forEach((t) => t.stop()));
    session = null;
    $("checkin").hidden = false;
    $("exam").hidden = true;
    say(`Could not start: ${error.message}`);
  }
});

async function copy(text, done) {
  try {
    await navigator.clipboard.writeText(text);
    $("copied").textContent = done;
  } catch {
    $("copied").textContent = "This browser did not allow copying.";
  }
}

// The token stays out of the command, so that it does not end up in the shell history.
$("copyCommand").addEventListener("click", () => copy(
  `ai-guardian agent --server ${location.origin} --session ${session.session_id}`,
  "Command copied. Run it in a terminal; it will ask for the token."));
$("copyToken").addEventListener("click", () => copy(session.token,
  "Token copied. Paste it when the agent asks, and do not share it."));

$("fullscreen").addEventListener("click", () => document.documentElement.requestFullscreen());
$("end").addEventListener("click", async () => {
  try {
    await api("/end", { method: "POST" });
    stop("Session ended. You can close this page.");
  } catch (error) {
    say(`Could not end the session: ${error.message}`);
  }
});
