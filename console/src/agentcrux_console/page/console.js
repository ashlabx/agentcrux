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

const money = (dollars) => (dollars >= 1 ? `$${dollars.toFixed(2)}` : `${(dollars * 100).toFixed(dollars < 0.1 ? 2 : 1)}¢`);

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
  overview: { projects: [], questions: [] }, runs: { runs: [], more: false }, run: null, answers: [],
  project: "", search: "", kind: "", limit: 50,  // what to show in the list of runs
  tab: "waiting", question: null, mode: "", text: "", bad: "",  // the inbox
  step: null,  // the step that is open
  loaded: false,
};
let held = null;  // an answer that can still be undone
let drawn = "";

const key = (q) => `${q.project}/${q.workflow_id}/${q.id}`;
const open = () => state.overview.questions.filter((q) => !(held && key(held.question) === key(q)));

/** ["inbox"], ["runs"], ["run", project, id] or ["projects"] */
function route() {
  const parts = location.hash.slice(1).split("/").map((part) => {
    try { return decodeURIComponent(part); } catch { return ""; }
  });
  if (parts[0] === "run" && parts.length === 3) return parts;
  return ["runs", "projects"].includes(parts[0]) ? [parts[0]] : ["inbox"];
}
const runLink = (project, id) => `#run/${encodeURIComponent(project)}/${encodeURIComponent(id)}`;

let asked = 0;
async function refresh() {
  const mine = ++asked;
  const [view, project, id] = route();
  try {
    const query = new URLSearchParams({ project: state.project, search: state.search, state: state.kind, limit: state.limit });
    const [overview, more] = await Promise.all([
      call("/api/overview"),
      view === "runs" ? call(`/api/runs?${query}`)
        : view === "run" ? call(`/api/run?${new URLSearchParams({ project, id })}`)
          : view === "inbox" && state.tab === "answered" ? call("/api/answers") : null,
    ]);
    if (mine !== asked) return;  // something else was chosen meanwhile
    state.overview = overview;
    if (view === "runs") state.runs = more;
    else if (view === "run") state.run = more;
    else if (more) state.answers = more.answers;
    state.loaded = true;
    $("problem").hidden = true;
  } catch (error) {
    if (mine !== asked) return;
    if (view === "run") state.run = null;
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
  el("p", {}, "Add a project by its folder, the one with its workflows.db. It shows up here right away."),
  el("pre", {}, "agentcrux-console add path/to/project"));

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

function runs() {
  const pick = (id, label, now, choices, set) => el("select", { id, "aria-label": label, input: (e) => { set(e.target.value); state.limit = 50; refresh(); } },
    choices.map(([v, text]) => { const o = el("option", { value: v }, text); o.selected = v === now; return o; }));
  const found = state.runs.runs;
  return [
    el("div", { class: "top" }, el("h1", {}, "Runs"),
      pick("project", "Project", state.project, [["", "All projects"], ...state.overview.projects.map((p) => [p.name, p.name])], (v) => { state.project = v; })),
    el("div", { class: "row space" },
      el("input", { id: "search", type: "search", class: "grow", placeholder: "Search by name", "aria-label": "Search runs", value: state.search, input: (e) => { state.search = e.target.value; state.limit = 50; refresh(); } }),
      pick("kind", "State", state.kind, [["", "Any state"], ...["waiting", "unfinished", "failed", "finished", "cancelled"].map((s) => [s, STATES[s]])], (v) => { state.kind = v; })),
    ...problems(),
    found.length ? el("div", {},
      el("div", { class: "head" }, el("span", {}, "Run"), el("span", {}, "State"), el("span", {}, "Project"), el("span", { class: "num" }, "Time, with waiting"), el("span", { class: "num" }, "Started")),
      found.map((r) => el("button", { class: "run", click: () => { location.hash = runLink(r.project, r.id); } },
        el("span", {}, el("b", {}, r.id), el("br"), el("small", {}, r.name)),
        el("span", { class: `st ${r.state}` }, STATES[r.state]), el("small", {}, r.project),
        el("span", { class: "num" }, r.ended ? took(r.ended - r.started) : ""), el("small", { class: "num" }, when(r.started))))) : null,
    !state.loaded ? el("p", { class: "empty" }, "Loading") : found.length ? null
      : state.overview.projects.length ? el("p", { class: "empty" }, "No runs match.") : addProject(),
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
      el("ul", {}, r.events.map((e) => el("li", { class: e.alert ? "warn" : "" }, `${clock(e.at)}  ${plain(e.text)}`)))),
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
      step.output && step.kind !== "agent" ? titled("Result", step.output) : null,
      step.error ? titled("Error", step.error) : null) : null);
}

const titled = (title, text) => el("div", {}, el("p", { class: "who" }, title), el("pre", {}, plain(text)));
const CALLS = { done: "Tool call", failed: "Tool call that failed", waiting: "Tool call that waits for you", started: "Tool call without a result", new: "Tool call that hasn’t started" };
function part(p) {
  if (p.kind !== "tool") return titled(p.kind === "asked" ? "Asked" : "Agent", p.text);
  return titled(CALLS[p.state], asCall(p.name, p.arguments) + (p.text ? `\n→ ${p.text}` : ""));
}

// ---------------------------------------------------------------- the projects

function projects() {
  const list = state.overview.projects;
  return [
    el("div", { class: "top" }, el("h1", {}, "Projects")),
    list.length ? el("ul", { class: "facts" }, list.map((p) => el("li", {}, el("b", {}, p.name),
      el("span", { class: "wrap" }, p.place, p.problem ? el("span", { class: "warn" }, `\n${plain(p.problem)}`) : null)))) : null,
    addProject(),
    list.length ? el("p", { class: "soft" }, "To take one off this page: agentcrux-console remove NAME. Its files stay.") : null,
  ];
}

// ---------------------------------------------------------------- drawing

function draw() {
  const [view, ...rest] = route();
  const count = open().length;
  $("count").textContent = count;
  $("count").hidden = !count;
  document.title = count ? `(${count}) agentcrux console` : "agentcrux console";
  const { overview, ...others } = state;
  // Without this, a refresh would close what is open and move the cursor for no reason.
  const now = JSON.stringify([view, rest, overview, others, held && key(held.question), $("problem").hidden, Math.floor(Date.now() / 60_000)]);
  if (now === drawn) return;
  drawn = now;
  for (const link of document.querySelectorAll("nav a")) {
    const on = link.hash === `#${view === "run" ? "runs" : view}`;
    if (on) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  const active = document.activeElement;
  const [id, from, to] = [active.id, active.selectionStart, active.selectionEnd];
  const opened = [...document.querySelectorAll("#view details")].map((d) => d.open);
  $("view").replaceChildren(...{ inbox, runs, run, projects }[view](...rest).filter(Boolean));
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
