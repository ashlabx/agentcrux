"use strict";
// Everything shown comes from models, tools and files, so it is only ever added as text.

const $ = (id) => document.getElementById(id);

function el(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(options)) {
    if (name === "class") node.className = value;
    else if (name === "value") node.value = value;
    else if (name === "click" || name === "input") node.addEventListener(name, value);
    else if (value !== null) node.setAttribute(name, String(value));
  }
  node.append(...children.flat(Infinity).filter((child) => child !== null && child !== ""));
  return node;
}
const button = (text, click, kind = "b") => el("button", { class: kind, click }, text);

// ---------------------------------------------------------------- talking to the server

// The secret is taken out of the address, so that it doesn't end up in the history. The browser
// keeps it, so that a bookmark works.
let secret = "";
try { secret = localStorage.getItem("secret") || ""; } catch { /* storage can be turned off */ }
if (/^#[\w-]{40,}$/.test(location.hash)) {
  secret = location.hash.slice(1);
  try { localStorage.setItem("secret", secret); } catch { /* it works until the page is closed */ }
  history.replaceState(null, "", `${location.pathname}#inbox`);
}

async function call(path, body) {
  const options = { headers: { "X-Agentcrux-Secret": secret } };
  // keepalive: an answer still goes out if the page is closed right after it.
  if (body) Object.assign(options, { method: "POST", body: JSON.stringify(body), keepalive: true });
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The console has stopped. Start it again with: agentcrux-console");
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

// ---------------------------------------------------------------- words

const STATES = {
  waiting: "Waiting for you", unfinished: "Not finished", finished: "Finished",
  failed: "Failed", cancelled: "Cancelled", done: "Done",
};
const MARKS = { done: "✓", waiting: "?", failed: "!" };

function when(ms) {
  if (!ms) return "";
  const minutes = (Date.now() - ms) / 60_000;
  if (minutes < 1) return "just now";
  if (minutes < 60) return `${Math.floor(minutes)} min ago`;
  const date = new Date(ms);
  const time = date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (date.toDateString() === new Date().toDateString()) return `today, ${time}`;
  return `${date.toLocaleDateString([], { day: "numeric", month: "short" })}, ${time}`;
}

const clock = (ms) => new Date(ms).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

function took(ms) {
  if (ms < 1000) return `${Math.round(ms)} ms`;
  if (ms < 60_000) return `${(ms / 1000).toFixed(1)} s`;
  if (ms < 3_600_000) return `${Math.round(ms / 60_000)} min`;
  if (ms < 172_800_000) return `${Math.round(ms / 3_600_000)} h`;
  return `${Math.round(ms / 86_400_000)} days`;
}

function money(amount) {
  const digits = amount === 0 || amount >= 1 ? 2 : amount >= 0.01 ? 3 : 4;
  return `${state.overview.currency}${amount.toFixed(digits)}`;
}
const count = (n) => n.toLocaleString();

// Characters that are invisible, or that reorder the text around them, could hide something.
const HIDDEN = /[\u0000-\u0008\u000b-\u001f\u007f-\u009f\u00ad\u061c\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]/g;
const plain = (text) => text.replace(HIDDEN, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
const value = (v) => plain(typeof v === "string" ? v : JSON.stringify(v, null, 2));

function asCall(name, values) {
  const parts = Object.entries(values).map(([key, v]) => `${key}=${JSON.stringify(v)}`);
  const line = `${name}(${parts.join(", ")})`;
  return plain(line.length < 60 ? line : `${name}(\n${parts.map((part) => `  ${part},\n`).join("")})`);
}

function said(reply) {
  const more = reply.reason || reply.text;
  const words = {
    approve: "Approved", edit: "Approved with changes", decline: "Declined", reject: "Declined",
    run_again: "Run it again", respond: "Answered",
  }[reply.type];
  return more ? `${words}: ${plain(more)}` : words;
}

// ---------------------------------------------------------------- state

const state = {
  overview: { projects: [], questions: [], currency: "" }, runs: { runs: [], more: false }, run: null, answers: [],
  project: "", search: "", kind: "", day: "", limit: 50,  // what to show in the list of runs
  trace: null, dash: null, days: 7, board: "overview",  // the dashboards
  tab: "waiting", question: null, mode: "", text: "", bad: "",  // the inbox
  step: null,  // the step that is open
  place: "", typed: null, folders: null, adding: null, removing: "",  // the projects
  loaded: false,
};
let held = null;  // an answer that can still be undone
let drawn = "";

const key = (q) => `${q.project}/${q.workflow_id}/${q.id}`;
const open = () => state.overview.questions.filter((q) => !(held && key(held.question) === key(q)));

/** ["inbox"], ["runs"], ["run" or "trace", project, id], ["dashboards"], ["projects"] or ["add"] */
function route() {
  const parts = location.hash.slice(1).split("/").map((part) => {
    try { return decodeURIComponent(part); } catch { return ""; }
  });
  if (["run", "trace"].includes(parts[0]) && parts.length === 3) return parts;
  return ["runs", "dashboards", "projects", "add"].includes(parts[0]) ? [parts[0]] : ["inbox"];
}
const runLink = (project, id, kind = "workflow") => `#${kind === "trace" ? "trace" : "run"}/${encodeURIComponent(project)}/${encodeURIComponent(id)}`;

let asked = 0;
let looked = { at: 0, place: null };  // the folder that was read last
let dashboard = { at: 0, query: "" };  // the last one that was read, as it takes more work
async function refresh() {
  const mine = ++asked;
  const [view, project, id] = route();
  try {
    const query = new URLSearchParams({ project: state.project, search: state.search, state: state.kind, day: state.day, limit: state.limit });
    const board = new URLSearchParams({ project: state.project, days: state.days }).toString();
    const stale = board !== dashboard.query || Date.now() - dashboard.at > 10_000;
    const { place } = state;
    const look = place !== looked.place || Date.now() - looked.at > 5000;
    const [overview, more] = await Promise.all([
      call("/api/overview"),
      view === "runs" ? call(`/api/runs?${query}`)
        : view === "run" || view === "trace" ? call(`/api/${view}?${new URLSearchParams({ project, id })}`)
        : view === "dashboards" && stale ? call(`/api/dashboard?${board}`)
        : view === "add" && look ? call(`/api/folders?${new URLSearchParams({ path: place })}`)
          : view === "inbox" && state.tab === "answered" ? call("/api/answers") : null,
    ]);
    if (mine !== asked) return;  // something else was chosen meanwhile
    state.overview = overview;
    if (view === "runs") state.runs = more;
    else if (view === "run" || view === "trace") state[view] = more;
    else if (view === "dashboards") {
      if (more) { state.dash = more; dashboard = { at: Date.now(), query: board }; }
    }
    else if (view === "add") {
      if (more) { state.folders = more; looked = { at: Date.now(), place }; }
    }
    else if (more) state.answers = more.answers;
    state.loaded = true;
    $("problem").hidden = true;
  } catch (error) {
    if (mine !== asked) return;
    if (view === "run" || view === "trace") state[view] = null;
    $("problem").textContent = error.message;
    $("problem").hidden = false;
  }
  draw();
}

// ---------------------------------------------------------------- answering

const HOLD = 5000;

function answer(question, reply) {
  sendHeld();
  held = { question, reply, timer: setTimeout(sendHeld, HOLD) };
  Object.assign(state, { mode: "", text: "", bad: "", question: null });
  const undo = () => {
    clearTimeout(held.timer);
    state.question = key(held.question);
    held = null;
    $("toast").hidden = true;
    draw();
  };
  $("toast").replaceChildren(
    el("span", {}, `${said(reply)}: ${question.call.name}. It goes out in 5 seconds.`),
    button("Undo", undo, ""),
  );
  $("toast").hidden = false;
  draw();
}

async function sendHeld() {
  if (!held) return;
  const { question, reply, timer } = held;
  clearTimeout(timer);
  $("toast").hidden = true;
  const gone = key(question);
  const sending = call("/api/answer", {
    project: question.project, workflow_id: question.workflow_id, question_id: question.id, answer: reply,
  });
  // It is off the list at once, and comes back with the next refresh if it didn't get through.
  held = null;
  state.overview.questions = state.overview.questions.filter((q) => key(q) !== gone);
  draw();
  try {
    await sending;
    refresh();
  } catch (error) {
    await refresh();
    $("problem").textContent = `The answer about ${question.call.name} wasn’t accepted: ${error.message}`;
    $("problem").hidden = false;
  }
}
addEventListener("pagehide", sendHeld);

// ---------------------------------------------------------------- the inbox

function inbox() {
  const list = open();
  const answered = state.tab === "answered";
  const title = answered ? "Answered" : !state.loaded ? "Inbox"
    : list.length === 0 ? "Nothing needs you" : list.length === 1 ? "1 decision needs you" : `${list.length} decisions need you`;
  const tab = (name, text) => el("button", {
    "aria-pressed": state.tab === name, click: () => { state.tab = name; draw(); refresh(); },
  }, text);
  return [
    el("div", { class: "top" }, el("h1", {}, title)),
    el("div", { class: "tabs space" }, tab("waiting", "Waiting"), tab("answered", "Answered")),
    ...problems(),
    answered ? history_() : list.length ? questions(list) : nothing(),
  ];
}

const problems = () => state.overview.projects.filter((p) => p.problem).map((p) =>
  el("p", { class: "note space" }, `${p.name} can’t be read just now. ${plain(p.problem)}`));

function nothing() {
  if (!state.loaded) return el("p", { class: "empty" }, "Loading");
  if (state.overview.projects.length) return el("p", { class: "empty" }, "Your agents carry on by themselves. New questions show up here.");
  return addProject();
}

const addProject = () => el("div", { class: "empty" },
  el("p", {}, "A project is a folder with a program that runs workflows. Start the program once, then add it here."),
  button("Add a project", () => startAdding(), "b go"));

function questions(list) {
  const chosen = list.find((q) => key(q) === state.question) || list[0];
  const choose = (q) => { Object.assign(state, { question: key(q), mode: "", text: "", bad: "" }); draw(); };
  return el("div", { class: "split" },
    el("div", { class: "list" }, list.map((q) => el("button", { "aria-current": q === chosen ? "true" : null, click: () => choose(q) },
      el("b", {}, q.call.interrupted ? `Did ${q.call.name} run?` : `${q.asker} wants to call ${q.call.name}`),
      el("small", {}, `${q.project} · ${when(q.since)}`),
      q.call.interrupted ? el("small", { class: "warn" }, "Stopped halfway") : null))),
    question(chosen));
}

function question(q) {
  const { name, arguments: values, interrupted } = q.call;
  const mode = (mode, text = "") => () => { Object.assign(state, { mode, text, bad: "" }); draw(); $("text")?.focus(); };
  const field = (label) => el("div", {}, el("label", { for: "text" }, label),
    el("textarea", { id: "text", value: state.text, input: (e) => { state.text = e.target.value; } }),
    state.bad ? el("p", { class: "warn", role: "alert" }, state.bad) : null);
  const words = (type, part) => () => {
    const text = state.text.trim();
    if (!text && type === "respond") { state.bad = "Say what happened."; draw(); return; }
    answer(q, text ? { type, [part]: text } : { type: "decline" });
  };
  const edited = () => {
    let changed;
    try { changed = JSON.parse(state.text); } catch { /* the same message */ }
    if (!changed || typeof changed !== "object" || Array.isArray(changed)) {
      state.bad = "This isn’t valid JSON. Check the quotes and commas."; draw(); return;
    }
    answer(q, { type: "edit", arguments: changed });
  };
  const back = button("Back", mode(""));
  const [input, buttons] = {
    edit: () => [field(`What ${name} gets`), [button("Approve with changes", edited, "b go"), back]],
    reject: () => [field("Why not? The agent reads this, and can try something else. You can leave it empty."), [button("Decline", words("reject", "reason"), "b go"), back]],
    respond: () => [field("What happened? The run goes on from your words."), [button("Send", words("respond", "text"), "b go"), back]],
    "": () => [null, interrupted
      ? [button("It ran", mode("respond", `${name} did run.`), "b go"), button("It didn’t, run it now", () => answer(q, { type: "run_again" })), button("Leave it", mode("reject"))]
      : [button("Approve", () => answer(q, { type: "approve" }), "b go"), button("Change", mode("edit", JSON.stringify(values, null, 2))), button("Decline", mode("reject"))]],
  }[state.mode]();
  return el("div", { class: "ask" },
    el("div", {},
      el("h2", {}, interrupted ? `Did ${name} run?` : `Call ${name}?`),
      el("p", { class: "soft" }, `${q.asker} in `, el("a", { class: "link", href: runLink(q.project, q.run) }, q.run), `, ${when(q.since)}`)),
    interrupted ? el("p", {}, `The program stopped after it started ${name}, and before it could save the result. Check whether it went through, then say what happened.`) : null,
    q.said ? el("p", { class: "wrap" }, plain(q.said)) : null,
    Object.keys(values).length
      ? el("dl", { class: "args" }, Object.entries(values).flatMap(([k, v]) => [el("dt", {}, plain(k)), el("dd", { class: "wrap" }, value(v))]))
      : el("p", { class: "soft" }, "It is called without any values."),
    input,
    el("div", { class: "row" }, buttons),
    q.facts.length ? el("div", {}, el("h3", {}, "What the run found so far"),
      el("ul", { class: "facts" }, q.facts.map((f) => el("li", {}, el("span", { class: "soft" }, f.name), el("span", { class: "wrap" }, plain(f.text)))))) : null,
    q.asked ? el("details", {}, el("summary", {}, `What ${q.asker} was asked to do`), el("pre", {}, plain(q.asked))) : null);
}

function history_() {
  if (!state.answers.length) return el("p", { class: "empty" }, "The answers you give here are listed on this page.");
  return el("div", {},
    el("ul", {}, state.answers.map((a) => el("li", {}, el("button", { class: "run", click: () => { location.hash = runLink(a.project, a.run); } },
      el("span", {}, el("b", {}, asCall(a.tool, a.arguments))),
      el("span", {}, said(a.reply)), el("small", {}, a.project), el("small", {}, a.run), el("small", { class: "num" }, when(a.at)))))),
    el("p", { class: "soft" }, "Only answers given in this console. It can’t tell who gave them."));
}

// ---------------------------------------------------------------- the list of runs

const pick = (id, label, now, choices, set) => el("select", { id, "aria-label": label, input: (e) => { set(e.target.value); state.limit = 50; refresh(); } },
  choices.map(([v, text]) => { const o = el("option", { value: v }, text); o.selected = String(v) === String(now); return o; }));
const pickProject = () => pick("project", "Project", state.project, [["", "All projects"], ...state.overview.projects.map((p) => [p.name, p.name])], (v) => { state.project = v; });

const NAMES = { "agent.run": "Agent", "llm.call": "Model call", "embedding.call": "Embedding" };
const nameOf = (r) => NAMES[r.name] || r.name;
const shortDay = (iso) => { const [y, m, d] = iso.split("-").map(Number); return new Date(y, m - 1, d).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" }); };

function runs() {
  const found = state.runs.runs;
  return [
    el("div", { class: "top" }, el("h1", {}, "Runs"),
      pickProject()),
    el("div", { class: "row space" },
      el("input", { id: "search", type: "search", class: "grow", placeholder: "Search by name", "aria-label": "Search runs", value: state.search, input: (e) => { state.search = e.target.value; state.limit = 50; refresh(); } }),
      pick("kind", "State", state.kind, [["", "Any state"], ...["waiting", "unfinished", "failed", "finished", "cancelled"].map((s) => [s, STATES[s]])], (v) => { state.kind = v; }),
      state.day ? button(`${shortDay(state.day)} ✕`, () => { state.day = ""; refresh(); }) : null),
    ...problems(),
    found.length ? el("div", {},
      el("div", { class: "head" }, el("span", {}, "Run"), el("span", {}, "State"), el("span", {}, "Project"), el("span", { class: "num" }, "Time, with waiting"), el("span", { class: "num" }, "Cost"), el("span", { class: "num" }, "Started")),
      found.map((r) => el("button", { class: "run", click: () => { location.hash = runLink(r.project, r.id, r.kind); } },
        el("span", {}, el("b", {}, r.kind === "trace" ? nameOf(r) : r.id), el("br"), el("small", {}, r.kind === "trace" ? `outside a workflow, ${r.id.slice(0, 8)}` : r.name)),
        el("span", { class: `st ${r.state}` }, STATES[r.state]), el("small", {}, r.project),
        el("span", { class: "num" }, r.ended ? took(r.ended - r.started) : ""), el("span", { class: "num" }, r.cost != null ? money(r.cost) : ""), el("small", { class: "num" }, when(r.started))))) : null,
    !state.loaded ? el("p", { class: "empty" }, "Loading") : found.length ? null
      : state.overview.projects.length ? el("p", { class: "empty" }, "No runs match.") : addProject(),
    state.runs.cut ? el("p", { class: "soft" }, "Only the newest 1,000 runs of each project were searched.") : null,
    state.runs.more ? el("p", { class: "top" }, button("Show more", () => { state.limit += 50; refresh(); }, "link")) : null,
  ];
}

// ---------------------------------------------------------------- one run

const working = (step) => step.spans.reduce((sum, [from, to]) => sum + (to - from), 0);

function run(project, id) {
  const r = state.run;
  if (!r || r.id !== id || r.project !== project) return [el("p", { class: "empty" }, $("problem").hidden ? "Loading" : "This run can’t be shown.")];
  const steps = r.columns.flat();
  const longest = Math.max(1, ...steps.map(working));
  const waits = open().find((q) => q.project === project && [q.run, q.workflow_id].includes(r.id));
  const toQuestion = () => {
    Object.assign(state, { tab: "waiting", question: key(waits), mode: "", text: "" });
    location.hash = "inbox";
  };
  const facts = [
    r.ended ? `took ${took(r.ended - r.started)}, with waiting` : null,
    r.cost !== null ? `cost ${money(r.cost)}` : null,
    `started ${when(r.started)}`,
  ].filter(Boolean).join(", ");
  return [
    el("div", { class: "top" },
      el("div", {},
        r.parent ? el("a", { class: "link", href: runLink(project, r.parent) }, `← ${r.parent}`) : el("a", { class: "link", href: "#runs" }, "← All runs"),
        el("h1", { class: "wrap" }, r.id),
        el("p", { class: "soft" }, `${r.name} in ${project}, ${facts}`)),
      el("span", { class: `st ${r.state}` }, STATES[r.state])),
    waits ? el("div", { class: "note row between space" }, el("span", {}, "This run waits for your answer."), button("Decide", toQuestion, "b go"))
      : r.answered && r.state === "unfinished" ? el("p", { class: "note space" }, "Your answer is saved. If the run doesn’t go on, its program isn’t running: start it again.") : null,
    r.error ? el("p", { class: "note space wrap" }, plain(r.error)) : null,
    el("h2", {}, "Steps"),
    steps.length ? el("div", {}, r.columns.map((column) => [
      column.length > 1 ? el("p", { class: "soft same" }, `${column.length} at the same time`) : null,
      ...column.map((step) => stepRow(project, step, longest)),
    ])) : el("p", { class: "soft" }, "None yet."),
    r.output ? el("div", {}, el("h2", { class: "top" }, "Result"), el("pre", {}, plain(r.output))) : null,
    el("details", { class: "top" }, el("summary", {}, "What happened when"),
      el("ul", {}, [...r.events.map((e) => ({ ...e, text: plain(e.text) })), ...r.logs.map(logEvent)].sort((a, b) => a.at - b.at)
        .map((e) => el("li", { class: e.alert ? "warn" : "" }, `${clock(e.at)}  ${e.text}`)))),
  ];
}

function stepRow(project, step, longest) {
  const isOpen = state.step === step.id;
  const time = working(step);
  const bar = el("i", { class: step.state });
  bar.style.width = `${(time / longest) * 100}%`;
  const line = step.state === "done" ? step.output.split("\n")[0] : step.state === "failed" ? step.error : STATES[step.state];
  return el("div", { class: "step" },
    el("button", { "aria-expanded": isOpen, click: () => { state.step = isOpen ? null : step.id; draw(); } },
      el("span", { class: `dot ${step.state}`, title: STATES[step.state] }, MARKS[step.state] || ""),
      el("span", {}, el("b", {}, step.name), el("small", {}, plain(line || "Done"))),
      el("span", { class: "track" }, time ? bar : null),
      el("span", { class: "num" }, time ? took(time) : ""),
      el("span", { class: "num soft" }, step.cost != null ? money(step.cost) : "")),
    isOpen ? el("div", { class: "more" },
      step.child ? el("a", { class: "link", href: runLink(project, step.child) }, "Open its own steps") : null,
      (step.trace || []).map(part),
      step.kind === "agent" && !(step.trace || []).length ? el("p", { class: "soft" }, "Its messages weren’t found. Add the project again with --chats and the file they are in.") : null,
      step.calls ? el("div", {}, el("p", { class: "who" }, "Calls"), el("ul", {}, step.calls.map(callLine))) : null,
      step.output && step.kind !== "agent" ? titled("Result", step.output) : null,
      step.error ? titled("Error", step.error) : null) : null);
}

const titled = (title, text) => el("div", {}, el("p", { class: "who" }, title), el("pre", {}, plain(text)));
const CALLS = { done: "Tool call", failed: "Tool call that failed", waiting: "Tool call that waits for you", started: "Tool call without a result", new: "Tool call that hasn’t started" };
function part(p) {
  if (p.kind !== "tool") return titled(p.kind === "asked" ? "Asked" : "Agent", p.text);
  return titled(CALLS[p.state], asCall(p.name, p.arguments) + (p.text ? `\n→ ${p.text}` : ""));
}

// ---------------------------------------------------------------- a run outside a workflow

const logEvent = (log) => ({
  at: log.at, alert: !["DEBUG", "INFO"].includes(log.level),
  text: plain([log.text, ...Object.entries(log.attributes).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)].join(" ")),
});
const spanName = (s) => plain(s.tool || (s.name === "agent.run" ? s.agent || "Agent" : NAMES[s.name] || s.name));

function about(s) {
  const tokens = s.input_tokens !== null || s.output_tokens !== null ? `${count(s.input_tokens || 0)} tokens in, ${count(s.output_tokens || 0)} out` : "";
  return plain([s.model, tokens, s.error].filter(Boolean).join(", "));
}

const callLine = (s) => el("li", { class: "call" },
  el("span", {}, spanName(s)), el("small", { class: s.error ? "warn" : "" }, about(s)),
  el("span", { class: "num" }, took(s.ended - s.started)), el("span", { class: "num soft" }, s.cost !== null ? money(s.cost) : ""));

function trace(project, id) {
  const t = state.trace;
  if (!t || t.id !== id || t.project !== project) return [el("p", { class: "empty" }, $("problem").hidden ? "Loading" : "This run can’t be shown.")];
  const { spans } = t;
  const byId = new Map(spans.map((s) => [s.id, s]));
  const root = spans.find((s) => !s.parent);
  const from = Math.min(...spans.map((s) => s.started));
  const to = Math.max(...spans.map((s) => s.ended), from + 1);
  const inside = new Map();
  for (const s of spans) {
    const parent = byId.has(s.parent) ? s.parent : "";
    inside.set(parent, [...(inside.get(parent) || []), s]);
  }
  const rows = [];
  const add = (parent, depth) => { for (const s of inside.get(parent) || []) if (!rows.some(([r]) => r === s)) { rows.push([s, depth]); add(s.id, depth + 1); } };
  add("", 0);
  const costs = spans.filter((s) => s.cost !== null);
  const kind = !root ? "unfinished" : root.error ? "failed" : "finished";
  return [
    el("div", { class: "top" },
      el("div", {},
        el("a", { class: "link", href: "#runs" }, "← All runs"),
        el("h1", {}, root ? spanName(root) : "Run"),
        el("p", { class: "soft" }, `outside a workflow, in ${project}, took ${took(to - from)}${costs.length ? `, cost ${money(costs.reduce((sum, s) => sum + s.cost, 0))}` : ""}, started ${when(from)}`)),
      el("span", { class: `st ${kind}` }, STATES[kind])),
    root ? null : el("p", { class: "note space" }, "This run is still busy, or its program stopped before it sent the rest."),
    root && root.error ? el("p", { class: "note space wrap" }, plain(root.error)) : null,
    el("h2", {}, "What it did"),
    el("div", {}, rows.map(([s, depth]) => spanRow(s, depth, from, to, t.logs))),
  ];
}

function spanRow(s, depth, from, to, logs) {
  const isOpen = state.step === s.id;
  const bar = el("i", { class: s.error ? "failed" : "" });
  bar.style.insetInlineStart = `${((s.started - from) / (to - from)) * 100}%`;
  bar.style.width = `${((s.ended - s.started) / (to - from)) * 100}%`;
  const name = el("span", {}, el("b", {}, spanName(s)), el("small", {}, about(s) || " "));
  name.style.paddingInlineStart = `${Math.min(depth, 6) * 20}px`;
  const mine = logs.filter((log) => log.span === s.id).map(logEvent);
  const details = Object.entries(s.attributes).filter(([, v]) => v !== "" && !(Array.isArray(v) && !v.length));
  return el("div", { class: "step" },
    el("button", { "aria-expanded": isOpen, click: () => { state.step = isOpen ? null : s.id; draw(); } },
      el("span", { class: `dot ${s.error ? "failed" : "done"}` }, s.error ? "!" : "✓"), name,
      el("span", { class: "track" }, bar),
      el("span", { class: "num" }, took(s.ended - s.started)),
      el("span", { class: "num soft" }, s.cost !== null ? money(s.cost) : "")),
    isOpen ? el("div", { class: "more" },
      s.error ? titled("Error", s.error) : null,
      details.length ? el("dl", { class: "args" }, details.flatMap(([k, v]) => [el("dt", {}, plain(k)), el("dd", { class: "wrap" }, value(v))])) : null,
      mine.length ? el("div", {}, el("p", { class: "who" }, "Logs"), el("ul", {}, mine.map((e) => el("li", { class: e.alert ? "warn" : "" }, `${clock(e.at)}  ${e.text}`)))) : null) : null);
}

// ---------------------------------------------------------------- the dashboards

const toRuns = (more) => { Object.assign(state, { search: "", kind: "", day: "", limit: 50, ...more }); location.hash = "runs"; };
const card = (title, note, body, wide = false) => el("section", { class: wide ? "wide" : "" }, el("h2", {}, title), el("small", {}, note), body);
const figure = (number, label, click) => click ? el("button", { click }, el("b", {}, number), el("small", {}, label)) : el("div", {}, el("b", {}, number), el("small", {}, label));

function perDay(days) {
  const top = Math.max(...days.map((d) => d.cost || 0));
  const text = (d) => `${shortDay(d.day)}: ${d.cost === null ? (d.calls ? "cost not known" : "nothing") : money(d.cost)}, ${count(d.calls)} model calls`;
  const rest = top ? `The highest bar is ${money(top)}.` : "No costs in these days.";
  const say = el("p", { class: "soft say", "aria-live": "polite" }, rest);
  return el("div", {},
    el("div", { class: "cols" }, days.map((d) => {
      const bar = el("i");
      bar.style.height = `${top ? ((d.cost || 0) / top) * 100 : 0}%`;
      const column = el("button", { "aria-label": text(d), click: () => toRuns({ day: d.day }) }, bar);
      for (const event of ["mouseenter", "focus"]) column.addEventListener(event, () => { say.textContent = text(d); });
      for (const event of ["mouseleave", "blur"]) column.addEventListener(event, () => { say.textContent = rest; });
      return column;
    })),
    el("div", { class: "x" }, el("span", {}, shortDay(days[0].day)), days.length > 1 ? el("span", {}, shortDay(days.at(-1).day)) : null),
    say);
}

function bars(rows, click) {
  const top = Math.max(...rows.map((r) => r.cost || 0));
  if (!rows.length) return el("p", { class: "soft" }, "None in this time.");
  return el("div", {}, rows.slice(0, 8).map((r) => {
    const bar = el("i");
    bar.style.width = `${top ? ((r.cost || 0) / top) * 100 : 0}%`;
    return el(click ? "button" : "div", { class: "bar", ...(click ? { click: () => click(r) } : {}) },
      el("span", {}, plain(r.name)), el("span", {}, r.cost ? bar : null), el("span", { class: "num" }, r.cost === null ? "not known" : money(r.cost)));
  }), rows.length > 8 ? el("p", { class: "soft" }, `and ${rows.length - 8} more`) : null);
}

const howTo = () => el("div", { class: "empty" },
  el("p", {}, "Costs and times come from what your programs send. Install agentcrux[otel], and give this to the model and to each agent:"),
  el("pre", {}, `observability = get_observability_provider(
    ObservabilityLayerConfig(provider="otel", extra={"service_name": "${state.project || "name-of-the-project"}"})
)`),
  el("p", {}, "Costs also need pricing in the model’s config."));

function dashboards() {
  const d = state.dash;
  const tab = (name, text) => el("button", { "aria-pressed": state.board === name, click: () => { state.board = name; draw(); } }, text);
  const page = [
    el("div", { class: "top" }, el("h1", {}, "Dashboards"),
      el("div", { class: "row" }, pickProject(),
        pick("days", "Time", state.days, [[1, "Today"], [7, "Last 7 days"], [14, "Last 14 days"], [30, "Last 30 days"]], (v) => { state.days = Number(v); }))),
    el("div", { class: "tabs" }, tab("overview", "Overview"), tab("cost", "Cost")),
  ];
  if (!d) return [...page, el("p", { class: "empty" }, "Loading")];
  if (!d.runs && !d.calls) return [...page, el("p", { class: "empty" }, "Nothing ran in this time."), howTo()];
  const spent = d.spent === null ? "–" : money(d.spent);
  const missing = d.spent !== null && d.unpriced ? el("p", { class: "note space" }, `The cost of ${count(d.unpriced)} of ${count(d.calls)} model calls isn’t known, as their model’s config has no pricing. The real total is higher.`) : null;
  const agents = d.by_agent.map((r) => ({ ...r, name: r.name || "No name" }));
  const costs = d.calls ? null : howTo();
  if (state.board === "cost") {
    if (costs) return [...page, costs];
    return [...page,
      el("div", { class: "kpi" }, figure(spent, "Spent"),
        figure(d.spent === null ? "–" : money(d.spent / d.days.length), "Per day"),
        figure(count(d.calls), "Model calls"),
        figure(count(d.input_tokens + d.output_tokens), "Tokens")),
      missing,
      el("div", { class: "cards" },
        card("Spending per day", "Click a day to see its runs", perDay(d.days), true),
        card("By agent", "Total cost", bars(agents)),
        card("By model", "Total cost", bars(d.by_model)),
        card("By project", "Click one to see only that project", bars(d.by_project, (r) => { state.project = r.name; refresh(); })),
        card("Most expensive runs", "Click one to see why", bars(d.costly.map((r) => ({ ...r, name: r.kind === "trace" ? `${r.project}, ${r.id.slice(0, 8)}` : r.id })), (r) => { location.hash = runLink(r.project, r.id, r.kind); }))),
    ];
  }
  const ended = d.finished + d.failed;
  const waiting = open().filter((q) => !state.project || q.project === state.project).length;
  return [...page,
    el("div", { class: "kpi" },
      figure(`${count(d.runs)}${d.cut ? "+" : ""}`, "Runs", () => toRuns({})),
      figure(ended ? `${Math.floor((d.finished / ended) * 100)}%` : "–", "Finished without an error"),
      figure(spent, "Spent", () => { state.board = "cost"; draw(); }),
      figure(count(waiting), "Waiting for you", () => { state.tab = "waiting"; location.hash = "inbox"; })),
    missing,
    el("div", { class: "cards" },
      costs ? el("section", { class: "wide" }, costs) : card("Spending per day", "Click a day to see its runs", perDay(d.days), true),
      costs ? null : card("Where the money goes", "By agent", bars(agents)),
      card("Latest failures", d.failed ? "Click one to see what went wrong" : "", d.failures.length ? el("div", {}, d.failures.map((r) => el("button", { class: "fail", click: () => { location.hash = runLink(r.project, r.id, r.kind); } },
        el("b", {}, r.kind === "trace" ? nameOf(r) : r.id), el("small", {}, when(r.started)), el("small", { class: "why" }, plain(r.error || ""))))) : el("p", { class: "soft" }, "None in this time."))),
  ];
}

// ---------------------------------------------------------------- the projects

async function change(path, body) {
  try {
    const done = await call(path, body);
    state.bad = "";
    return done;
  } catch (error) {
    state.bad = error.message;
    draw();
    return null;
  }
}

function startAdding() {
  Object.assign(state, { place: "", typed: null, folders: null, adding: null, bad: "" });
  looked = { at: 0, place: null };
  location.hash = "add";
}

function projects() {
  const list = state.overview.projects;
  const remove = async (name) => {
    if (await change("/api/remove", { name })) { state.removing = ""; if (state.project === name) state.project = ""; refresh(); }
  };
  if (!list.length) return [el("div", { class: "top" }, el("h1", {}, "Projects")), state.loaded ? addProject() : el("p", { class: "empty" }, "Loading")];
  return [
    el("div", { class: "top" }, el("h1", {}, "Projects"), button("Add a project", startAdding, "b go")),
    state.bad ? el("p", { class: "note space", role: "alert" }, plain(state.bad)) : null,
    el("ul", { class: "facts projects" }, list.map((p) => el("li", {},
      el("button", { class: "link", click: () => toRuns({ project: p.name }) }, plain(p.name)),
      el("span", { class: "wrap" }, p.place ? plain(p.place) : "Only sends traces. To see its workflows too, add its folder under the same name.",
        p.problem ? el("span", { class: "warn" }, `\n${plain(p.problem)}`) : null),
      !p.place ? el("span") : state.removing === p.name
        ? el("span", { class: "row" }, el("span", {}, "Its files stay."), button("Remove", () => remove(p.name)), button("Keep", () => { state.removing = ""; draw(); }))
        : button("Remove", () => { Object.assign(state, { removing: p.name, bad: "" }); draw(); }, "link")))),
  ];
}

// ---------------------------------------------------------------- adding a project

const lastPart = (path) => path.split(/[\\/]/).filter(Boolean).at(-1) || path;

function add() {
  const now = state.folders;
  const top = el("div", { class: "top" }, el("div", {}, el("a", { class: "link", href: "#projects" }, "← All projects"), el("h1", {}, "Add a project")));
  if (state.adding) return [top, nameIt()];
  const go = (path) => { Object.assign(state, { place: path, typed: null, bad: "" }); refresh(); };
  if (!now) return [top, $("problem").hidden ? el("p", { class: "empty" }, "Loading") : button("Start from the home folder", () => go("~"))];
  const field = el("input", { id: "place", class: "grow", "aria-label": "Folder", spellcheck: "false", autocomplete: "off", value: state.typed ?? now.path, input: (e) => { state.typed = e.target.value; } });
  field.addEventListener("keydown", (e) => { if (e.key === "Enter") go(field.value.trim()); });
  const found = (f, name) => el("li", { class: "folder" }, el("span", { class: "wrap" }, el("b", {}, plain(name)), el("br"),
    el("small", {}, `${count(f.runs)} ${f.runs === 1 ? "run" : "runs"} in ${plain(lastPart(f.file))}`)),
  f.project ? el("small", {}, `Added as ${plain(f.project)}`) : button("Add", () => { state.adding = { file: f.file, name: lastPart(f.file.slice(0, -lastPart(f.file).length)) }; state.bad = ""; draw(); $("name").select(); }, "b go"));
  const all = [...now.found.map((f) => found(f, lastPart(now.path))), ...now.folders.flatMap((folder) => folder.found.map((f) => found(f, folder.name)))];
  return [top,
    el("div", { class: "row space" }, field, button("Open", () => go(field.value.trim())),
      now.up ? button("Up", () => go(now.up)) : null, button("Home", () => go("~"))),
    el("h2", {}, "With workflows"),
    all.length ? el("ul", { class: "space" }, all) : el("p", { class: "soft space" }, "None right here. Open the folder of your program. If it’s new, start the program once, and it shows up here."),
    el("h2", {}, "Folders"),
    now.folders.length ? el("ul", {}, now.folders.map((folder) => el("li", {}, el("button", { class: "folder open", click: () => { go(folder.path); scrollTo(0, 0); } },
      el("span", { class: "wrap" }, plain(folder.name)), el("span", { class: "soft", "aria-hidden": "true" }, "›"))))) : el("p", { class: "soft" }, "No folders in here."),
  ];
}

function nameIt() {
  const { file, name } = state.adding;
  const save = async () => {
    const done = await change("/api/add", { file, name: state.adding.name });
    if (done) { state.adding = null; toRuns({ project: done.name }); }
  };
  const field = el("input", { id: "name", value: name, autocomplete: "off", input: (e) => { state.adding.name = e.target.value; } });
  field.addEventListener("keydown", (e) => { if (e.key === "Enter") save(); });
  return el("div", { class: "naming" },
    el("p", { class: "soft wrap" }, plain(file)),
    el("label", { for: "name" }, "Name"), field,
    el("p", { class: "soft" }, "If the program sends traces, use its service_name here, so that the costs end up with the right runs."),
    el("p", { class: "note" }, "Only add projects that you trust. Reading a project’s records can run code that is hidden in them."),
    state.bad ? el("p", { class: "warn", role: "alert" }, plain(state.bad)) : null,
    el("div", { class: "row" }, button("Add this project", save, "b go"), button("Back", () => { Object.assign(state, { adding: null, bad: "" }); draw(); })));
}

// ---------------------------------------------------------------- drawing

function draw() {
  const [view, ...rest] = route();
  const waiting = open().length;
  $("count").textContent = waiting;
  $("count").hidden = !waiting;
  document.title = waiting ? `(${waiting}) agentcrux console` : "agentcrux console";
  const { overview, ...others } = state;
  // Without this, a refresh would close what is open and move the cursor for no reason.
  const now = JSON.stringify([view, rest, overview, others, held && key(held.question), $("problem").hidden, Math.floor(Date.now() / 60_000)]);
  if (now === drawn) return;
  drawn = now;
  for (const link of document.querySelectorAll("nav a")) {
    const on = link.hash === `#${{ run: "runs", trace: "runs", add: "projects" }[view] || view}`;
    if (on) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  const active = document.activeElement;
  const [id, from, to] = [active.id, active.selectionStart, active.selectionEnd];
  const opened = [...document.querySelectorAll("#view details")].map((d) => d.open);
  $("view").replaceChildren(...{ inbox, runs, run, trace, dashboards, projects, add }[view](...rest).filter(Boolean));
  if (samePlace === location.hash) document.querySelectorAll("#view details").forEach((d, i) => { d.open = Boolean(opened[i]); });
  samePlace = location.hash;
  if (id && $(id) && $("view").contains($(id))) {
    $(id).focus();
    try { $(id).setSelectionRange(from, to); } catch { /* a select has none */ }
  }
}
let samePlace = "";

addEventListener("hashchange", () => { state.step = null; scrollTo(0, 0); draw(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, 2000);
draw();
refresh();
