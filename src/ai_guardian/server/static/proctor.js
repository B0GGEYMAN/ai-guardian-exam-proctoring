const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("proctorToken") || "";
let selected = null, shown = null, threshold = 0.6, timer = null, clockOffset = 0;

const say = (text) => { $("message").textContent = text; };
const clock = (ts) => new Date(ts * 1000).toLocaleTimeString();
const pretty = (label) => label.replaceAll("_", " ");

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function svg(tag, attributes) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

async function api(path, method = "GET", body) {
  const response = await fetch(path, {
    method,
    headers: { Authorization: `Bearer ${token}`, ...(body && { "Content-Type": "application/json" }) },
    body: body && JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) throw Object.assign(new Error(data.message), { status: response.status });
  return data;
}

// Run an action, show any error, and sign out when the token is refused.
async function attempt(action) {
  try {
    await action();
    say("");
  } catch (error) {
    say(error.message);
    if (error.status === 401) {
      clearInterval(timer);
      sessionStorage.removeItem("proctorToken");
      $("dashboard").hidden = true;
      $("login").hidden = false;
    }
  }
}

const duration = (seconds) =>
  seconds < 600 ? `${Math.round(seconds)} s` : `${Math.round(seconds / 60)} min`;

function status(session, now) {
  const silent = Math.round((session.ended_at ?? now) - session.last_seen);
  let text = silent > 5 ? `no new picture for ${duration(silent)}` : "live";
  if (session.ended_at) text = silent > 5 ? `ended ${duration(silent)} after the last picture` : "ended";
  if (!session.gaps) return text;
  return `${text}, not seen ${duration(session.unseen)} in ${session.gaps} pause${session.gaps > 1 ? "s" : ""}`;
}

function drawSessions(sessions, now) {
  $("noSessions").hidden = sessions.length > 0;
  $("sessions").replaceChildren(...sessions.map((s) => el("tr", {},
    el("td", { textContent: `${s.name} (${s.student_id})` }),
    el("td", { textContent: status(s, now) }),
    el("td", { textContent: s.ended_at ? "n/a" : s.risk === null ? "none yet" : s.risk.toFixed(2) }),
    el("td", { textContent: `${s.pending} of ${s.flags}` }),
    el("td", {}, el("button", {
      type: "button", className: "quiet", textContent: "Open",
      onclick: () => { selected = s.id; attempt(refresh); },
    })))));
}

function drawChart(detail) {
  const box = $("chart"), width = box.clientWidth, height = 220;
  const left = 34, right = 10, top = 10, bottom = 24;
  const points = detail.timeline;
  const end = points.length ? points.at(-1).ts : Date.now() / 1000 + clockOffset;
  const start = end - 300;
  const x = (ts) => left + (Math.max(ts, start) - start) / 300 * (width - left - right);
  const y = (risk) => top + (1 - risk) * (height - top - bottom);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img",
    "aria-label": `Risk over time; latest ${points.length ? points.at(-1).risk.toFixed(2) : "none"}` });

  for (const f of detail.flags.filter((f) => f.end_ts > start)) {
    root.append(svg("rect", { class: "flag", x: x(f.start_ts), y: top,
      width: Math.max(2, x(f.end_ts) - x(f.start_ts)), height: height - top - bottom }));
  }
  for (const tick of [0, 0.5, 1]) {
    root.append(svg("line", { class: "grid", x1: left, x2: width - right, y1: y(tick), y2: y(tick) }));
    const label = svg("text", { x: 4, y: y(tick) + 4 });
    label.textContent = tick.toFixed(1);
    root.append(label);
  }
  for (const [minutes, anchor] of [[5, "start"], [2.5, "middle"], [0, "end"]]) {
    const label = svg("text", { x: x(end - minutes * 60), y: height - 6, "text-anchor": anchor });
    label.textContent = clock(end - minutes * 60);
    root.append(label);
  }
  root.append(svg("line", { class: "threshold", x1: left, x2: width - right, y1: y(threshold), y2: y(threshold) }));

  // Break the line where samples are missing instead of drawing through the gap.
  const visible = points.filter((p) => p.ts >= start);
  const path = visible.map((p, i) =>
    `${i && p.ts - visible[i - 1].ts < 3 ? "L" : "M"}${x(p.ts).toFixed(1)},${y(p.risk).toFixed(1)}`).join("");
  root.append(svg("path", { class: "risk", d: path }));

  const cursor = svg("line", { class: "cursor", y1: top, y2: height - bottom, visibility: "hidden" });
  const tip = el("div", { className: "tip", hidden: true });
  root.append(cursor);
  root.addEventListener("pointermove", (event) => {
    if (!visible.length) return;
    const at = event.clientX - root.getBoundingClientRect().left;
    const near = visible.reduce((a, b) => Math.abs(x(b.ts) - at) < Math.abs(x(a.ts) - at) ? b : a);
    cursor.setAttribute("x1", x(near.ts));
    cursor.setAttribute("x2", x(near.ts));
    cursor.setAttribute("visibility", "visible");
    tip.textContent = `${clock(near.ts)}  risk ${near.risk.toFixed(2)}, ${pretty(near.label)}`;
    tip.hidden = false;
    tip.style.left = `${Math.min(x(near.ts) + 8, width - tip.offsetWidth)}px`;
  });
  root.addEventListener("pointerleave", () => {
    cursor.setAttribute("visibility", "hidden");
    tip.hidden = true;
  });
  box.replaceChildren(root, tip);
}

function drawFlags(flags) {
  if (!flags.length) return $("flags").replaceChildren(el("li", { textContent: "No flags in this session." }));
  $("flags").replaceChildren(...flags.map((f) => el("li", {},
    el("b", { textContent: pretty(f.label) }),
    ` ${clock(f.start_ts)} to ${clock(f.end_ts)}, peak risk ${f.confidence.toFixed(2)}, review: ${f.review}`,
    el("ul", {}, ...f.reasons.map((reason) => el("li", { textContent: reason }))),
    el("div", { className: "row" }, ...["confirmed", "dismissed"].filter((r) => r !== f.review).map((review) =>
      el("button", {
        type: "button", className: "quiet", textContent: review === "confirmed" ? "Confirm" : "Dismiss",
        onclick: ({ target }) => attempt(async () => {
          target.blur(); // the list is not redrawn while it has focus
          await api(`/api/proctor/flags/${f.id}/review`, "POST", { review });
          await refresh();
        }),
      }))))));
}

// ``cut``: the total of each type that has more events than the server sends.
function cutNote(cut) {
  const totals = Object.entries(cut).map(([type, total]) => `${total} ${pretty(type)}`);
  return totals.length ? `Only the latest 50 of each type are listed. In all: ${totals.join(", ")}.` : "";
}

async function refresh() {
  const overview = await api("/api/proctor/overview");
  clockOffset = overview.now - Date.now() / 1000;
  threshold = overview.threshold;
  if (document.activeElement !== $("threshold")) $("threshold").value = threshold;
  const { scorer, objects, faces } = overview.signals;
  $("signals").textContent = `Scorer: ${scorer}. Object detection: ${objects}. Face model: ${faces}. ` +
    `Data kept ${overview.retention_days} days.`;
  drawSessions(overview.sessions, overview.now);
  if (!overview.sessions.some((s) => s.id === selected)) selected = null;
  $("detail").hidden = !selected;
  if (!selected) return;
  const detail = await api(`/api/proctor/sessions/${selected}`);
  if (detail.id !== selected) return; // a late answer; another session was opened meanwhile
  shown = detail;
  $("detailTitle").textContent = `${detail.name} (${detail.student_id})`;
  drawChart(detail);
  if (!$("flags").contains(document.activeElement)) drawFlags(detail.flags);
  $("eventsCut").textContent = cutNote(detail.events_cut);
  $("events").replaceChildren(...detail.events.map((e) =>
    el("li", { textContent: `${clock(e.ts)}: ${pretty(e.type)}${e.detail ? ` (${e.detail})` : ""}` })));
}

async function open() {
  await refresh();
  sessionStorage.setItem("proctorToken", token);
  $("login").hidden = true;
  $("dashboard").hidden = false;
  clearInterval(timer);
  timer = setInterval(() => attempt(refresh), 2000);
}

$("login").addEventListener("submit", (event) => {
  event.preventDefault();
  token = $("token").value;
  $("token").value = "";
  attempt(open);
});
$("thresholdForm").addEventListener("submit", (event) => {
  event.preventDefault();
  $("threshold").blur();
  attempt(async () => {
    await api("/set_threshold", "POST", { threshold: Number($("threshold").value) });
    await refresh();
  });
});
$("addStudent").addEventListener("submit", (event) => {
  event.preventDefault();
  attempt(async () => {
    const added = await api("/api/proctor/students", "POST", Object.fromEntries(new FormData(event.target)));
    $("code").textContent = `Access code for ${added.student_id}: ${added.access_code} (shown once)`;
    event.target.reset();
  });
});
$("delete").addEventListener("click", () => {
  if (!confirm(`Delete the scores, events and flags of ${shown.name} for good?`)) return;
  attempt(async () => {
    await api(`/api/proctor/sessions/${shown.id}`, "DELETE");
    selected = null;
    await refresh();
  });
});
if (token) attempt(open);
