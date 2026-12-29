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
    throw Object.assign(new Error("The console has stopped. Start it again with: agentcrux-console"), { stopped: true });
  }
  const data = await response.json();
  if (!response.ok) throw new Error(data.error);
  return data;
}

// ---------------------------------------------------------------- words

const STATES = {
  waiting: "Awaiting decision", unfinished: "Not finished", finished: "Completed",
  failed: "Failed", cancelled: "Cancelled", done: "Completed",
};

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
  trace: null, dash: null, days: 7,  // the dashboards
  tab: "waiting", question: null, mode: "", text: "", bad: "",  // the inbox
  step: null,  // the step that is open
  workflows: null,  // of each project
  chat: null, picked: "", sending: false,  // the chat
  place: "", typed: null, folders: null, adding: null, removing: "",  // the projects
  loaded: false,
};
let held = null;  // an answer that can still be undone
let drawn = "";

const key = (q) => `${q.project}/${q.workflow_id}/${q.id}`;
const open = () => state.overview.questions.filter((q) => !(held && key(held.question) === key(q)));

/** ["inbox"], ["runs"], ["chat", id], ["run" or "trace", project, id], ["overview"], ["cost"], ["projects"] or ["add"] */
function route() {
  const parts = location.hash.slice(1).split("/").map((part) => {
    try { return decodeURIComponent(part); } catch { return ""; }
  });
  if (["run", "trace"].includes(parts[0]) && parts.length === 3) return parts;
  if (parts[0] === "chat") return ["chat", parts[1] || ""];
  return ["runs", "overview", "cost", "projects", "add"].includes(parts[0]) ? [parts[0]] : ["inbox"];
}
const runLink = (project, id, kind = "workflow") => `#${kind === "trace" ? "trace" : "run"}/${encodeURIComponent(project)}/${encodeURIComponent(id)}`;

let asked = 0;
let looked = { at: 0, place: null };  // the folder that was read last
let dashboard = { at: 0, query: "" };  // the last one that was read, as it takes more work
let listed = 0;  // when the workflows were asked for

async function refresh() {
  const mine = ++asked;
  const [view, project, id] = route();
  try {
    const query = new URLSearchParams({ project: state.project, search: state.search, state: state.kind, day: state.day, limit: state.limit });
    const board = new URLSearchParams({ project: state.project, days: state.days }).toString();
    const stale = board !== dashboard.query || Date.now() - dashboard.at > 10_000;
    const { place } = state;
    const look = place !== looked.place || Date.now() - looked.at > 5000;
    const old = !state.workflows || Date.now() - listed > 5000;
    const [overview, more] = await Promise.all([
      call("/api/overview"),
      view === "runs" ? call(`/api/runs?${query}`)
        : view === "run" || view === "trace" ? call(`/api/${view}?${new URLSearchParams({ project, id })}`)
        : view === "chat" ? call(`/api/chat?${new URLSearchParams({ id: project })}`)
        : (view === "overview" || view === "cost") && stale ? call(`/api/dashboard?${board}`)
        : view === "projects" && old ? call("/api/workflows")
        : view === "add" && look ? call(`/api/folders?${new URLSearchParams({ path: place })}`)
          : view === "inbox" && state.tab === "answered" ? call("/api/answers") : null,
    ]);
    if (mine !== asked) return;  // something else was chosen meanwhile
    state.overview = overview;
    if (view === "runs") state.runs = more;
    else if (view === "run" || view === "trace") state[view] = more;
    else if (view === "overview" || view === "cost") {
      if (more) { state.dash = more; dashboard = { at: Date.now(), query: board }; }
    }
    else if (view === "chat") state.chat = more;
    else if (view === "projects") {
      if (more) { state.workflows = more; listed = Date.now(); }
    }
    else if (view === "add") {
      if (more) { state.folders = more; looked = { at: Date.now(), place }; }
    }
    else if (more) state.answers = more.answers;
    state.loaded = true;
    live(true);
    $("problem").hidden = true;
  } catch (error) {
    if (mine !== asked) return;
    if (view === "run" || view === "trace") state[view] = null;
    $("problem").textContent = error.message;
    $("problem").hidden = false;
    live(!error.stopped);
  }
  draw();
}

function live(on) {
  $("live").textContent = on ? "Live" : "Disconnected";
  $("live").className = on ? "" : "off";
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
    el("span", {}, `${said(reply)}: ${question.call.name}. Sends in 5 seconds.`),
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
    $("problem").textContent = `The decision on ${question.call.name} wasn’t accepted: ${error.message}`;
    $("problem").hidden = false;
  }
}
addEventListener("pagehide", sendHeld);

// ---------------------------------------------------------------- pieces that all pages use

const ICONS = {
  check: "M4 10.5l4 4 8-9", alert: "M10 4v8M10 15.5v.5", clock: "M10 5v5.5l3 2", dots: "M5 10h.5M10 10h.5M15 10h.5",
  next: "M7.5 4.5l6 5.5-6 5.5", folder: "M2.5 5.5v10h15v-8.5H10L8 4.5H2.5z",
  shield: "M10 2.5l6 2.2v4.6c0 3.7-2.5 6.6-6 8.2-3.5-1.6-6-4.5-6-8.2V4.7zM7.3 9.8l2 2 3.6-3.8",
  list: "M3 5h9M6 10h11M4 15h8", chat: "M3 4h14v10H9l-4 3v-3H3zM7 9h6", chart: "M3 17h14M5.5 17v-5M10 17V4M14.5 17V8.5",
};
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  for (const [k, v] of [["class", "i"], ["viewBox", "0 0 20 20"], ["aria-hidden", "true"]]) svg.setAttribute(k, v);
  path.setAttribute("d", ICONS[name]);
  svg.append(path);
  return svg;
}

const badge = (kind, text = STATES[kind]) => el("span", { class: `st ${kind}` }, text);
const exact = (ms) => new Date(ms).toLocaleString([], { dateStyle: "medium", timeStyle: "medium" });
const ago = (ms, kind = "") => el("span", { class: kind, title: ms ? exact(ms) : null }, when(ms));
const dash = "–";

/** The top of a page: where it is, its title, a line about it, and what can be done there. */
const page = (title, { crumbs = [], about = "", state: kind = "", actions = [] } = {}) => el("div", { class: "page" },
  el("div", {},
    crumbs.length ? el("p", { class: "crumbs" }, crumbs.map(([text, href], i) => [i ? el("span", { "aria-hidden": "true" }, "/") : null, el("a", { href }, text)])) : null,
    el("div", { class: "title" }, el("h1", {}, title), kind ? badge(kind) : null),
    about ? el("p", {}, about) : null),
  actions.filter(Boolean).length ? el("div", { class: "row" }, actions) : null);
const panel = (title, note, ...body) => el("section", { class: "panel" },
  title ? el("header", {}, el("h2", {}, title), note ? el("small", {}, note) : null) : null, body);
const empty = (sign, title, text, ...more) => el("div", { class: "panel empty" }, icon(sign), el("h2", {}, title), text ? el("p", {}, text) : null, more);
const loading = () => el("div", { class: "panel quiet" }, "Loading");
const props = (pairs) => el("dl", { class: "panel props" }, pairs.filter(Boolean).map(([name, v]) => el("div", {}, el("dt", {}, name), el("dd", {}, v))));
const fields = (values) => el("dl", { class: "fields" }, Object.entries(values).map(([k, v]) => el("div", {}, el("dt", {}, plain(k)), el("dd", { class: "wrap" }, value(v)))));

const problems = () => state.overview.projects.filter((p) => p.problem).map((p) =>
  el("p", { class: "note bad" }, `${p.name} can’t be read right now. ${plain(p.problem)}`));
const addProject = () => empty("folder", "Connect your first project",
  "A project is a folder with a program that runs workflows. Start the program once, then add its folder here.",
  button("Add project", () => startAdding(), "b go"));

// ---------------------------------------------------------------- approvals

function inbox() {
  const list = open();
  const answered = state.tab === "answered";
  const tab = (name, text) => el("button", {
    "aria-pressed": state.tab === name, click: () => { state.tab = name; draw(); refresh(); },
  }, text);
  return [
    page("Approvals", { about: "Actions that agents may only take with your consent." }),
    el("div", { class: "tabs" }, tab("waiting", list.length ? `Pending (${list.length})` : "Pending"), tab("answered", "History")),
    ...problems(),
    answered ? history_() : list.length ? questions(list) : nothing(),
  ];
}

function nothing() {
  if (!state.loaded) return loading();
  if (state.overview.projects.length) return empty("shield", "No pending approvals", "Your agents are working without open questions. New requests appear here by themselves.");
  return addProject();
}

function questions(list) {
  const chosen = list.find((q) => key(q) === state.question) || list[0];
  const choose = (q) => { Object.assign(state, { question: key(q), mode: "", text: "", bad: "" }); draw(); };
  return el("div", { class: "panel split" },
    el("div", { class: "list" }, list.map((q) => el("button", { "aria-current": q === chosen ? "true" : null, click: () => choose(q) },
      el("b", {}, q.call.interrupted ? `Did ${q.call.name} run?` : q.call.name),
      el("small", {}, `Requested by ${q.asker}`),
      el("small", {}, `${q.project}, ${when(q.since)}`),
      q.call.interrupted ? el("small", { class: "warn" }, "Interrupted") : null))),
    question(chosen));
}

function question(q, inChat = false) {
  const { name, arguments: values, interrupted } = q.call;
  const mode = (mode, text = "") => () => { Object.assign(state, { mode, text, bad: "" }); draw(); $("text")?.focus(); };
  const field = (label, kind = "words") => el("div", {}, el("label", { for: "text" }, label),
    el("textarea", { id: "text", class: kind, value: state.text, input: (e) => { state.text = e.target.value; } }),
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
  const back = button("Cancel", mode(""));
  const [input, buttons] = {
    edit: () => [field("Parameters, as JSON", ""), [button("Approve with changes", edited, "b go"), back]],
    reject: () => [field("Reason (optional). The agent reads it and can try something else."), [button("Decline", words("reject", "reason"), "b no"), back]],
    respond: () => [field("What happened? The run continues from your words."), [button("Send", words("respond", "text"), "b go"), back]],
    "": () => [null, interrupted
      ? [button("It ran", mode("respond", `${name} did run.`), "b go"), button("It didn’t, run it now", () => answer(q, { type: "run_again" })), button("Decline", mode("reject"), "b no")]
      : [button("Approve", () => answer(q, { type: "approve" }), "b go"), button("Edit parameters", mode("edit", JSON.stringify(values, null, 2))), button("Decline", mode("reject"), "b no")]],
  }[state.mode]();
  return el("div", { class: "ask" },
    el("div", {},
      inChat ? null : badge("waiting", interrupted ? "Interrupted" : "Approval required"),
      el("h2", {}, interrupted ? `Did ${name} run?` : name),
      inChat ? el("p", { class: "soft" }, `Requested by ${q.asker}`) : el("p", { class: "soft" }, `Requested by ${q.asker} in `, el("a", { class: "link", href: runLink(q.project, q.run) }, q.run), " ", ago(q.since))),
    interrupted ? el("p", {}, `The program stopped after it started ${name}, before it could save the result. Check whether it went through, then record what happened.`) : null,
    el("div", {}, el("h3", {}, "Parameters"),
      Object.keys(values).length ? fields(values) : el("p", { class: "soft" }, "None.")),
    q.said ? el("div", {}, el("h3", {}, "The agent’s explanation"), el("p", { class: "wrap" }, plain(q.said))) : null,
    input,
    el("div", { class: "row actions" }, buttons),
    q.facts.length && !inChat ? el("div", {}, el("h3", {}, "Findings from earlier steps"), fields(Object.fromEntries(q.facts.map((f, i) => [q.facts.findIndex((o) => o.name === f.name) === i ? f.name : `${f.name} (${i + 1})`, f.text])))) : null,
    q.asked && !inChat ? el("div", {}, el("h3", {}, `Instructions to ${q.asker}`), el("pre", {}, plain(q.asked))) : null);
}

function history_() {
  if (!state.answers.length) return empty("list", "No decisions yet", "Decisions made in this console are listed here.");
  return el("div", { class: "panel answers" },
    el("div", { class: "tr th" }, el("span", {}, "Action"), el("span", {}, "Decision"), el("span", {}, "Run"), el("span", { class: "num" }, "Decided")),
    state.answers.map((a) => el("a", { class: "tr", href: runLink(a.project, a.run) },
      el("span", { class: "mono wrap" }, asCall(a.tool, a.arguments)),
      el("span", {}, said(a.reply)),
      el("span", {}, a.run, el("small", {}, a.project)), ago(a.at, "num soft"))),
    el("p", { class: "more-rows soft" }, "Only decisions made in this console are listed. It doesn’t record who made them."));
}

// ---------------------------------------------------------------- chat

let draft = "";  // not in the state, so that typing doesn't redraw the page

const SETUP = `DBOS.launch()
serve(handle_expense)  # from agentcrux.dbos`;
const keyOf = (offer) => `${offer.project}/${offer.name}`;

let toWrite = false;  // whether to put the cursor in the message, once it is there

/** Opens an empty chat with a workflow, given as in keyOf(). */
function newChat(picked) {
  draft = "";
  state.picked = picked;
  toWrite = true;
  location.hash = "chat";
  draw();
}

function chat(id) {
  const now = state.chat;
  const top = (actions = []) => page("Chat", { about: "Tell an agent what you need. Each message starts a run of its workflow.", actions });
  if (!now) return [top(), $("problem").hidden ? loading() : null];
  const { offers, chats } = now;
  if (!offers.length && !chats.length) return [top(), empty("chat", "No program offers a chat yet",
    "Let your program offer its workflow, as below, and leave it running. It then appears here by itself. Its project must be added to this console.",
    el("pre", {}, SETUP), state.overview.projects.length ? null : button("Add project", () => startAdding(), "b go"))];
  const thread = now.chat && now.chat.id === id ? now.chat : null;
  const start = () => newChat(thread ? `${thread.project}/${thread.workflow}` : state.picked);
  return [top([button("New chat", start, id ? "b go" : "b")]),
    el("div", { class: "panel split chat" },
      el("div", { class: "list" }, chats.length ? chats.map((c) => el("a", { href: `#chat/${c.id}`, "aria-current": c.id === id ? "true" : null },
        el("b", { class: "cut" }, plain(c.title)), el("small", {}, `${c.workflow} (${c.project}), ${when(c.at)}`))) : el("p", { class: "quiet" }, "Your chats are listed here.")),
      id && !thread ? el("p", { class: "quiet" }, "Loading") : conversation(thread, offers))];
}

function conversation(thread, offers) {
  const offer = thread ? offers.find((o) => o.project === thread.project && o.name === thread.workflow)
    : offers.find((o) => keyOf(o) === state.picked) || offers[0];
  const last = thread?.messages.at(-1);
  const busy = Boolean(last) && ["unfinished", "waiting"].includes(last.state);
  const send = async () => {
    if (!draft.trim() || state.sending || busy) return;
    state.sending = true;
    draw();
    const done = await change("/api/say", { project: offer.project, workflow: offer.name, text: draft, chat: thread?.id || "" });
    state.sending = false;
    if (done) {
      draft = "";
      toEnd = true;
      if (thread) await refresh(); else location.hash = `chat/${done.id}`;
    }
    draw();
  };
  const field = el("textarea", { id: "draft", class: "words", rows: 2, "aria-label": "Message", value: draft, placeholder: offer ? `Message ${offer.name}` : "", input: (e) => { draft = e.target.value; } });
  field.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  return el("div", { class: "talk" },
    thread ? el("p", { class: "with" }, el("b", {}, thread.workflow), el("small", {}, thread.project))
      : offers.length > 1 ? el("p", { class: "with" }, el("label", { for: "workflow" }, "Workflow"),
        pick("workflow", "Workflow", offer ? keyOf(offer) : "", offers.map((o) => [keyOf(o), `${o.name} (${o.project})`]), (v) => { state.picked = v; }))
        : offer ? el("p", { class: "with" }, el("b", {}, offer.name), el("small", {}, offer.project)) : null,
    el("div", { class: "messages" }, thread ? thread.messages.map((m) => [
      el("p", { class: "mine wrap", title: exact(m.at) }, plain(m.text)), reply(thread, m)])
      : el("div", { class: "hello" }, icon("chat"), el("h2", {}, offer ? "What do you need?" : "No workflow is on offer now"), offer?.about ? el("p", {}, plain(offer.about)) : null)),
    offer ? el("div", { class: "write" },
      state.bad ? el("p", { class: "warn", role: "alert" }, plain(state.bad)) : null,
      el("div", { class: "row" }, field, Object.assign(button(state.sending ? "Sending" : "Send", send, "b go"), { disabled: state.sending || busy })),
      el("small", {}, busy ? "You can write again when this run has ended." : offer.history ? "The agent sees the earlier messages of this chat." : "Each message stands alone. The agent doesn’t see the earlier ones."))
      : thread ? el("p", { class: "quiet" }, "This workflow is no longer on offer.") : null);
}

/** What became of a message: the steps while it runs, a request for approval, and the reply. */
function reply(thread, m) {
  const link = el("a", { class: "link", href: runLink(thread.project, m.run) }, m.run);
  const head = (kind, text) => el("p", { class: "row" }, kind ? badge(kind, text) : null, el("small", {}, link));
  const asks = open().find((q) => q.project === thread.project && q.run === m.run);
  if (!m.state) return el("div", { class: "theirs" }, el("p", { class: "soft" }, "This run is no longer on record."));
  if (m.state === "finished") return el("div", { class: "theirs" }, el("p", { class: "wrap" }, m.reply ? plain(m.reply) : "Done. The workflow returned no text."), head());
  if (m.state === "failed") return el("div", { class: "theirs" }, head("failed"), el("p", { class: "wrap warn" }, plain(m.error)));
  if (m.state === "cancelled") return el("div", { class: "theirs" }, head("cancelled"));
  if (m.queued) {
    const { late } = m;
    return el("div", { class: "theirs" }, head("unfinished", late ? "Waiting for the program" : "Starting"),
      late ? el("p", {}, `${thread.project} doesn’t seem to be running, or is busy. Start its program, and it takes this message. `,
        button("Take it back", async () => { await change("/api/cancel", { project: thread.project, run: m.run }); refresh(); }, "link")) : null);
  }
  return el("div", { class: `theirs ${asks ? "asks" : ""}` }, head(asks ? "waiting" : "unfinished", asks ? (asks.call.interrupted ? "Interrupted" : "Approval required") : "Working"),
    m.steps?.length ? el("ul", { class: "doing" }, m.steps.map((s) => el("li", {}, el("span", { class: `mark ${s.state}` }, icon(SIGNS[s.state] || "dots")), s.name))) : null,
    asks ? question(asks, true) : null);
}

// ---------------------------------------------------------------- the list of runs

const pick = (id, label, now, choices, set) => el("select", { id, "aria-label": label, input: (e) => { set(e.target.value); state.limit = 50; refresh(); } },
  choices.map(([v, text]) => { const o = el("option", { value: v }, text); o.selected = String(v) === String(now); return o; }));
const pickProject = () => pick("project", "Project", state.project, [["", "All projects"], ...state.overview.projects.map((p) => [p.name, p.name])], (v) => { state.project = v; });

const NAMES = { "agent.run": "Agent run", "llm.call": "Model call", "embedding.call": "Embedding" };
const nameOf = (r) => NAMES[r.name] || r.name;
const dayOf = (iso) => { const [y, m, d] = iso.split("-").map(Number); return new Date(y, m - 1, d); };
const shortDay = (iso) => dayOf(iso).toLocaleDateString([], { weekday: "short", day: "numeric", month: "short" });

function runs() {
  const found = state.runs.runs;
  const filtered = state.search || state.kind || state.day || state.project;
  return [
    page("Runs", { about: "Every workflow, and every agent that ran outside one.", actions: [pickProject()] }),
    el("div", { class: "row" },
      el("input", { id: "search", type: "search", class: "grow", placeholder: "Search by run or workflow name", "aria-label": "Search runs", value: state.search, input: (e) => { state.search = e.target.value; state.limit = 50; refresh(); } }),
      pick("kind", "Status", state.kind, [["", "Any status"], ...["waiting", "unfinished", "failed", "finished", "cancelled"].map((s) => [s, STATES[s]])], (v) => { state.kind = v; }),
      state.day ? button(`${shortDay(state.day)} ✕`, () => { state.day = ""; refresh(); }) : null),
    ...problems(),
    !state.loaded ? loading() : found.length ? el("div", { class: "panel runs" },
      el("div", { class: "tr th" }, el("span", {}, "Run"), el("span", {}, "Status"), el("span", {}, "Project"), el("span", { class: "num", title: "Includes the time spent waiting for a decision" }, "Duration"), el("span", { class: "num" }, "Cost"), el("span", { class: "num" }, "Started")),
      found.map((r) => el("a", { class: "tr", href: runLink(r.project, r.id, r.kind) },
        el("span", {}, el("b", { class: "wrap" }, r.kind === "trace" ? nameOf(r) : r.id), el("small", {}, r.kind === "trace" ? `Outside a workflow, ${r.id.slice(0, 8)}` : r.name)),
        badge(r.state), el("span", { class: "cut" }, r.project),
        el("span", { class: "num" }, r.ended ? took(r.ended - r.started) : dash), el("span", { class: "num" }, r.cost != null ? money(r.cost) : dash), ago(r.started, "num soft"))),
      state.runs.more ? el("p", { class: "more-rows" }, button("Load more", () => { state.limit += 50; refresh(); }, "link")) : null)
      : state.overview.projects.length ? empty("list", filtered ? "No runs match these filters" : "No runs yet", filtered ? "" : "Start one of your programs, and its runs appear here.",
        filtered ? button("Clear filters", () => { Object.assign(state, { search: "", kind: "", day: "", project: "" }); refresh(); }) : null) : addProject(),
    state.runs.cut ? el("p", { class: "soft" }, "Only the newest 1,000 runs of each project were searched.") : null,
  ];
}

// ---------------------------------------------------------------- one run

const working = (step) => step.spans.reduce((sum, [from, to]) => sum + (to - from), 0);
const missing = () => ($("problem").hidden ? loading() : empty("alert", "This run can’t be shown", ""));
const costOf = (cost) => el("span", { class: "num" }, cost != null ? money(cost) : dash);
const stepHead = (name, time) => el("div", { class: "sh th" }, el("span"), el("span", {}, name), el("span", {}, time), el("span", { class: "num" }, "Duration"), el("span", { class: "num" }, "Cost"), el("span"));

function run(project, id) {
  const r = state.run;
  if (!r || r.id !== id || r.project !== project) return [page(id, { crumbs: [["Runs", "#runs"]] }), missing()];
  const steps = r.columns.flat();
  const longest = Math.max(1, ...steps.map(working));
  const waits = open().find((q) => q.project === project && [q.run, q.workflow_id].includes(r.id));
  const toQuestion = () => {
    Object.assign(state, { tab: "waiting", question: key(waits), mode: "", text: "" });
    location.hash = "inbox";
  };
  const events = [...r.events.map((e) => ({ ...e, text: plain(e.text) })), ...r.logs.map(logEvent)].sort((a, b) => a.at - b.at);
  return [
    page(r.id, { crumbs: [["Runs", "#runs"], ...(r.parent ? [[r.parent, runLink(project, r.parent)]] : [])], state: r.state }),
    waits ? el("div", { class: "note" }, el("span", {}, "This run is waiting for your decision."), button("Review request", toQuestion, "b go"))
      : r.answered && r.state === "unfinished" ? el("p", { class: "note" }, "Your decision is saved. If the run doesn’t continue, its program isn’t running: start it again.") : null,
    r.error ? el("p", { class: "note bad wrap" }, plain(r.error)) : null,
    props([["Workflow", r.name], ["Project", project], ["Started", ago(r.started)],
      ["Duration", r.ended ? el("span", { title: "Includes the time spent waiting for a decision" }, took(r.ended - r.started)) : dash], ["Cost", r.cost !== null ? money(r.cost) : dash]]),
    panel("Steps", "", steps.length ? [stepHead("Step", "Relative duration"), r.columns.map((column) => [
      column.length > 1 ? el("p", { class: "same" }, `${column.length} steps in parallel`) : null,
      ...column.map((step) => stepRow(project, step, longest)),
    ])] : el("p", { class: "quiet" }, "No steps yet.")),
    r.output ? panel("Result", "", el("div", { class: "body" }, el("pre", {}, plain(r.output)))) : null,
    panel("Activity", "", el("ul", { class: "events" }, events.map(eventRow))),
  ];
}

const eventRow = (e) => el("li", { class: `event ${e.alert ? "warn" : ""}` }, el("span", { class: "soft num", title: exact(e.at) }, clock(e.at)), el("span", {}, e.text));
const SIGNS = { done: "check", failed: "alert", waiting: "clock" };
function row({ id, state: kind, name, line, depth = 0, from = 0, share, time, cost, failed }, body) {
  const isOpen = state.step === id;
  const bar = el("i", { class: failed ? "failed" : kind });
  bar.style.insetInlineStart = `${from * 100}%`;
  bar.style.width = `${share * 100}%`;
  const title = el("span", {}, el("b", {}, name), line ? el("small", {}, line) : null);
  title.style.paddingInlineStart = `${Math.min(depth, 6) * 20}px`;
  return el("div", { class: "step" },
    el("button", { class: "sh", "aria-expanded": isOpen, click: () => { state.step = isOpen ? null : id; draw(); } },
      el("span", { class: `mark ${kind}`, title: STATES[kind] }, icon(SIGNS[kind] || "dots")), title,
      el("span", { class: "track" }, share ? bar : null),
      el("span", { class: "num" }, time === null ? dash : took(time)), costOf(cost), icon("next")),
    isOpen ? el("div", { class: "more" }, body()) : null);
}

function stepRow(project, step, longest) {
  const time = working(step);
  const line = step.state === "done" ? step.output.slice(0, 300).replace(/\s+/g, " ") : step.state === "failed" ? step.error : STATES[step.state];
  return row({ id: step.id, state: step.state, name: step.name, line: plain(line || ""), share: time / longest, time: time || null, cost: step.cost }, () => [
    step.child ? el("a", { class: "link", href: runLink(project, step.child) }, "Open the steps of this workflow") : null,
    (step.trace || []).map(part),
    step.kind === "agent" && !(step.trace || []).length ? el("p", { class: "soft" }, "Its messages weren’t found. Add the project again with agentcrux-console add, --chats and the file they are in.") : null,
    step.output && step.kind !== "agent" ? titled("Result", step.output) : null,
    step.error ? titled("Error", step.error) : null,
    step.calls ? el("div", { class: "said" }, el("p", { class: "who" }, "Calls"), el("ul", {}, step.calls.map(callLine))) : null]);
}

const titled = (title, text) => el("div", { class: "said" }, el("p", { class: "who" }, title), el("pre", {}, plain(text)));
const CALLS = { done: "Tool call", failed: "Failed tool call", waiting: "Awaiting decision", started: "No result saved", new: "Not started" };
function part(p) {
  if (p.kind !== "tool") return titled(p.kind === "asked" ? "Instructions" : "Agent", p.text);
  return titled(CALLS[p.state], asCall(p.name, p.arguments) + (p.text ? `\n→ ${p.text}` : ""));
}

// ---------------------------------------------------------------- a run outside a workflow

const logEvent = (log) => ({
  at: log.at, alert: !["DEBUG", "INFO"].includes(log.level),
  text: plain([log.text, ...Object.entries(log.attributes).map(([k, v]) => `${k}=${typeof v === "string" ? v : JSON.stringify(v)}`)].join(" ")),
});
const spanName = (s) => plain(s.tool || (s.name === "agent.run" ? s.agent || "Agent run" : NAMES[s.name] || s.name));

function about(s) {
  const tokens = s.input_tokens !== null || s.output_tokens !== null ? `${count(s.input_tokens || 0)} tokens in, ${count(s.output_tokens || 0)} out` : "";
  return plain([s.model, tokens, s.error].filter(Boolean).join(", "));
}

const callLine = (s) => el("li", { class: "call" },
  el("span", {}, spanName(s)), el("small", { class: s.error ? "warn" : "" }, about(s)),
  el("span", { class: "num" }, took(s.ended - s.started)), costOf(s.cost));

function trace(project, id) {
  const t = state.trace;
  const crumbs = [["Runs", "#runs"]];
  if (!t || t.id !== id || t.project !== project) return [page("Run", { crumbs }), missing()];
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
  const sum = (name) => spans.reduce((total, s) => total + (s[name] || 0), 0);
  return [
    page(root ? spanName(root) : "Run", { crumbs, state: !root ? "unfinished" : root.error ? "failed" : "finished" }),
    root ? null : el("p", { class: "note" }, "This run is still in progress, or its program stopped before it sent the rest."),
    root && root.error ? el("p", { class: "note bad wrap" }, plain(root.error)) : null,
    props([["Project", project], ["Trace", el("span", { class: "mono" }, id.slice(0, 16))], ["Started", ago(from)], ["Duration", took(to - from)],
      ["Cost", spans.some((s) => s.cost !== null) ? money(sum("cost")) : dash], ["Tokens", count(sum("input_tokens") + sum("output_tokens"))]]),
    panel("Trace", "", stepHead("Operation", "Timeline"), rows.map(([s, depth]) => spanRow(s, depth, from, to, t.logs))),
  ];
}

function spanRow(s, depth, from, to, logs) {
  const mine = logs.filter((log) => log.span === s.id).map(logEvent);
  const details = Object.entries(s.attributes).filter(([, v]) => v !== "" && !(Array.isArray(v) && !v.length));
  return row({
    id: s.id, state: s.error ? "failed" : "done", name: spanName(s), line: about(s), depth, cost: s.cost,
    from: (s.started - from) / (to - from), share: (s.ended - s.started) / (to - from), time: s.ended - s.started,
  }, () => [
    s.error ? titled("Error", s.error) : null,
    details.length ? fields(Object.fromEntries(details)) : null,
    mine.length ? el("div", {}, el("p", { class: "who" }, "Logs"), el("ul", {}, mine.map(eventRow))) : null,
    !s.error && !details.length && !mine.length ? el("p", { class: "soft" }, "No more details were sent.") : null]);
}

// ---------------------------------------------------------------- the dashboards

const toRuns = (more) => { Object.assign(state, { search: "", kind: "", day: "", limit: 50, ...more }); location.hash = "runs"; };
const kpi = (label, number, note, href) => el(href ? "a" : "div", { class: "panel kpi", href: href || null }, el("span", {}, label), el("b", {}, number), el("small", {}, note));

/** The marks of an axis: up to five round numbers, from 0 to at least `top`. */
function marks(top) {
  const rough = top / 4;
  const size = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 2.5, 5, 10].find((n) => n * size >= rough * 0.999) * size;
  const steps = Math.ceil(top / step - 0.001);
  const digits = Math.max(0, -Math.floor(Math.log10(step) + 1e-9) + (/^2\.?5/.test(String(+(step / size).toPrecision(3))) ? 1 : 0));
  return { most: step * steps, labels: Array.from({ length: steps + 1 }, (_, i) => `${state.overview.currency}${(step * (steps - i)).toFixed(i === steps ? 0 : digits)}`) };
}

function perDay(days) {
  const top = Math.max(...days.map((d) => d.cost || 0));
  if (!top) return el("p", { class: "quiet" }, "No costs in this period.");
  const { most, labels } = marks(top);
  const cost = (d) => (d.cost === null ? (d.calls ? "Cost not known" : "No spend") : money(d.cost));
  const calls = (d) => `${count(d.calls)} model ${d.calls === 1 ? "call" : "calls"}`;
  const tip = el("div", { class: "tip", hidden: "" });
  const show = (d, i) => () => {
    tip.replaceChildren(el("b", {}, cost(d)), `${shortDay(d.day)}, ${calls(d)}`);
    const middle = ((i + 0.5) / days.length) * 100;
    tip.style.left = `${middle}%`;
    tip.style.transform = `translateX(${middle < 20 ? "-10%" : middle > 80 ? "-90%" : "-50%"})`;
    tip.hidden = false;
  };
  const every = Math.ceil(days.length / 7);
  return el("div", { class: "chart" },
    el("div", { class: "ys", "aria-hidden": "true" }, labels.map((text) => el("span", {}, text))),
    el("div", { class: "plot" },
      el("div", { class: "grid" }, labels.map(() => el("i"))),
      el("div", { class: "cols" }, days.map((d, i) => {
        const bar = el("i");
        bar.style.height = `${((d.cost || 0) / most) * 100}%`;
        const column = el("button", { "aria-label": `${shortDay(d.day)}: ${cost(d)}, ${calls(d)}. Show its runs`, click: () => toRuns({ day: d.day }) }, bar);
        for (const event of ["mouseenter", "focus"]) column.addEventListener(event, show(d, i));
        for (const event of ["mouseleave", "blur"]) column.addEventListener(event, () => { tip.hidden = true; });
        return column;
      })), tip),
    el("div", { class: "xs", "aria-hidden": "true" }, days.map((d, i) => el("span", {}, (days.length - 1 - i) % every ? "" : dayOf(d.day).toLocaleDateString([], { month: "short", day: "numeric" })))));
}

/** Rows with a bar. `link` makes an address from a row, and `click` does something with it. */
function bars(rows, total, { link, click } = {}) {
  const top = Math.max(...rows.map((r) => r.cost || 0));
  if (!rows.length) return el("p", { class: "quiet" }, "Nothing in this period.");
  return el("div", { class: "bars" }, rows.slice(0, 8).map((r) => {
    const bar = el("i");
    bar.style.width = `${top ? ((r.cost || 0) / top) * 100 : 0}%`;
    const more = link ? { href: link(r) } : click ? { click: () => click(r) } : {};
    return el(link ? "a" : click ? "button" : "div", { class: "bar", ...more },
      el("span", { class: "cut", title: plain(r.name) }, plain(r.name)), el("span", { class: "track" }, r.cost ? bar : null),
      el("span", { class: "num" }, r.cost === null ? "Unknown" : money(r.cost)),
      el("small", { class: "num" }, r.cost && total ? `${Math.round((r.cost / total) * 100)}%` : ""));
  }), rows.length > 8 ? el("p", { class: "quiet" }, `${rows.length - 8} more`) : null);
}

const howTo = () => empty("chart", "Send traces to see costs",
  "Install agentcrux[otel], and pass this to the model and to each agent. Costs also need pricing in the model’s config.",
  el("pre", {}, `observability = get_observability_provider(
    ObservabilityLayerConfig(provider="otel", extra={"service_name": "${state.project || "name-of-the-project"}"})
)`));

function dashboard_(title, about, body) {
  const d = state.dash;
  const top = page(title, { about, actions: [pickProject(),
    pick("days", "Period", state.days, [[1, "Today"], [7, "Last 7 days"], [14, "Last 14 days"], [30, "Last 30 days"]], (v) => { state.days = Number(v); })] });
  if (!d) return [top, loading()];
  if (!d.runs && !d.calls) return [top, empty("chart", "No activity in this period", "Choose a longer period, or start one of your programs."), howTo()];
  const warning = d.spent !== null && d.unpriced ? el("p", { class: "note" }, `${count(d.unpriced)} of ${count(d.calls)} model calls have no pricing in their config, so the real total is higher.`) : null;
  return [top, ...problems(), warning, ...body(d, d.spent === null ? dash : money(d.spent), d.by_agent.map((r) => ({ ...r, name: r.name || "Unnamed agent" })))];
}
const wide = (section) => { section.classList.add("wide"); return section; };
const spending = (d) => wide(panel("Spend per day", "Select a day to see its runs", perDay(d.days)));

const overview = () => dashboard_("Overview", "Health and spend across your projects.", (d, spent, agents) => {
  const ended = d.finished + d.failed;
  const waiting = open().filter((q) => !state.project || q.project === state.project);
  return [
    el("div", { class: "kpis" },
      kpi("Runs", `${count(d.runs)}${d.cut ? "+" : ""}`, `${count(d.finished)} completed, ${count(d.failed)} failed`, "#runs"),
      kpi("Success rate", ended ? `${Math.floor((d.finished / ended) * 100)}%` : dash, ended ? `Of ${count(ended)} runs that ended` : "No run has ended yet"),
      kpi("Total spend", spent, `${count(d.calls)} model calls`, "#cost"),
      kpi("Pending approvals", count(waiting.length), waiting.length ? `Oldest: ${when(waiting[0].since)}` : "Nothing is waiting", "#inbox")),
    el("div", { class: "cards" },
      d.calls ? spending(d) : wide(howTo()),
      d.calls ? panel("Spend by agent", "Share of total", bars(agents, d.spent)) : null,
      panel("Recent failures", "", d.failures.length ? el("div", { class: "fails" }, d.failures.map((r) => el("a", { class: "tr", href: runLink(r.project, r.id, r.kind) },
        el("span", {}, el("b", {}, r.kind === "trace" ? nameOf(r) : r.id), el("small", { class: "wrap" }, plain(r.error || ""))), ago(r.started, "soft")))) : el("p", { class: "quiet" }, "No failures in this period."))),
  ];
});

const cost = () => dashboard_("Cost", "Where the money goes, by agent, model, project and run.", (d, spent, agents) => (!d.calls ? [howTo()] : [
  el("div", { class: "kpis" },
    kpi("Total spend", spent, d.days.length === 1 ? "Today" : `Last ${d.days.length} days`),
    kpi("Average per day", d.spent === null ? dash : money(d.spent / d.days.length), "Days without runs included"),
    kpi("Model calls", count(d.calls), `${count(d.failed_calls)} failed`),
    kpi("Tokens", count(d.input_tokens + d.output_tokens), `${count(d.input_tokens)} in, ${count(d.output_tokens)} out`)),
  el("div", { class: "cards" },
    spending(d),
    panel("By agent", "Share of total", bars(agents, d.spent)),
    panel("By model", "Share of total", bars(d.by_model, d.spent)),
    panel("By project", "Select one to filter", bars(d.by_project, d.spent, { click: (r) => { state.project = r.name; refresh(); } })),
    panel("Most expensive runs", "Share of total", bars(d.costly.map((r) => ({ ...r, name: r.kind === "trace" ? `${r.project}, ${r.id.slice(0, 8)}` : r.id })), d.spent, { link: (r) => runLink(r.project, r.id, r.kind) }))),
]));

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
  const top = page("Projects", { about: "The programs on this computer that this console shows.", actions: [list.length ? button("Add project", startAdding, "b go") : null] });
  if (!list.length) return [top, state.loaded ? addProject() : loading()];
  return [
    top,
    state.bad ? el("p", { class: "note bad", role: "alert" }, plain(state.bad)) : null,
    el("div", { class: "panel projects" },
      el("div", { class: "tr th" }, el("span", {}, "Name"), el("span", {}, "Location"), el("span", {}, "Status"), el("span")),
      list.map((p) => [el("div", { class: "tr" },
        el("button", { class: "link", click: () => toRuns({ project: p.name }) }, plain(p.name)),
        el("span", { class: p.place ? "mono wrap" : "soft" }, p.place ? plain(p.place) : "To see its workflows too, add its folder under the same name.",
          p.problem ? el("small", { class: "warn" }, plain(p.problem)) : null),
        p.problem ? badge("failed", "Unreadable") : p.place ? badge("ok", "Connected") : badge("", "Traces only"),
        !p.place ? el("span") : state.removing === p.name
          ? el("span", { class: "row" }, el("small", {}, "Files are kept."), button("Remove", () => remove(p.name), "b no"), button("Cancel", () => { state.removing = ""; draw(); }))
          : el("span", { class: "row" }, button("Remove", () => { Object.assign(state, { removing: p.name, bad: "" }); draw(); }))), workflowsOf(p)])),
  ];
}

/** The workflows of a project, each with a way to chat with it. */
function workflowsOf(project) {
  const all = state.workflows?.[project.name];
  if (!all || project.problem) return null;
  if (!all.length) return el("p", { class: "flows soft" }, "No workflows yet. They appear once the program offers one or has run one.");
  return el("div", { class: "flows" },
    el("ul", {}, all.map((w) => el("li", {}, icon("list"),
      el("span", { class: "grow" }, el("b", { class: "wrap" }, plain(w.name)), w.about ? el("span", { class: "soft wrap" }, plain(w.about)) : null,
        el("small", {}, w.last ? `Last run ${when(w.last)}` : "Not run yet")),
      w.offered ? Object.assign(button("Chat", () => newChat(keyOf({ project: project.name, name: w.name })), "b go"), { ariaLabel: `Chat with ${w.name}` })
        : el("small", { class: "off" }, "Chat is off")))),
    all.some((w) => !w.offered) ? el("small", {}, "To turn chat on, pass the workflow to serve() in its program, along with the others. It must take the message as its first argument.") : null);
}

// ---------------------------------------------------------------- adding a project

const lastPart = (path) => path.split(/[\\/]/).filter(Boolean).at(-1) || path;

function add() {
  const now = state.folders;
  const top = page("Add project", { crumbs: [["Projects", "#projects"]], about: state.adding ? "Check the name, then connect it." : "Open the folder of your program. Folders with workflows are listed first." });
  if (state.adding) return [top, nameIt()];
  const go = (path) => { Object.assign(state, { place: path, typed: null, bad: "" }); refresh(); };
  if (!now) return [top, $("problem").hidden ? loading() : button("Start from the home folder", () => go("~"))];
  const field = el("input", { id: "place", class: "grow mono", "aria-label": "Folder", spellcheck: "false", autocomplete: "off", value: state.typed ?? now.path, input: (e) => { state.typed = e.target.value; } });
  field.addEventListener("keydown", (e) => { if (e.key === "Enter") go(field.value.trim()); });
  const found = (f, name) => el("li", { class: "folder found" }, icon("list"), el("span", {}, el("b", {}, plain(name)), " ",
    el("small", {}, `${count(f.runs)} ${f.runs === 1 ? "run" : "runs"} in ${plain(lastPart(f.file))}`)),
  f.project ? badge("ok", `Added as ${plain(f.project)}`) : button("Add", () => { state.adding = { file: f.file, name: lastPart(f.file.slice(0, -lastPart(f.file).length)) }; state.bad = ""; draw(); $("name").select(); }, "b go"));
  const all = [...now.found.map((f) => found(f, lastPart(now.path))), ...now.folders.flatMap((folder) => folder.found.map((f) => found(f, folder.name)))];
  return [top,
    el("div", { class: "row" }, field, button("Open", () => go(field.value.trim())),
      now.up ? button("Up", () => go(now.up)) : null, button("Home", () => go("~"))),
    panel("Workflows found", "", all.length ? el("ul", {}, all) : el("p", { class: "quiet" }, "None in this folder. If your program is new, start it once, and it appears here.")),
    panel("Folders", "", now.folders.length ? el("ul", {}, now.folders.map((folder) => el("li", {}, el("button", { class: "folder open", click: () => { go(folder.path); scrollTo(0, 0); } },
      icon("folder"), el("span", {}, plain(folder.name)), icon("next"))))) : el("p", { class: "quiet" }, "No folders in here.")),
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
  return el("div", { class: "panel naming" },
    el("div", {}, el("p", { class: "who" }, "File"), el("p", { class: "mono wrap" }, plain(file))),
    el("div", {}, el("label", { for: "name" }, "Name"), field,
      el("small", {}, "If the program sends traces, use its service_name, so that costs match the right runs.")),
    el("p", { class: "note" }, "Only add projects that you trust. Reading a project’s records can run code that is hidden in them."),
    state.bad ? el("p", { class: "warn", role: "alert" }, plain(state.bad)) : null,
    el("div", { class: "row" }, button("Add project", save, "b go"), button("Back", () => { Object.assign(state, { adding: null, bad: "" }); draw(); })));
}

// ---------------------------------------------------------------- light and dark

const THEMES = { "": "Same theme as the computer", light: "Light theme", dark: "Dark theme" };
let theme = "";
try { theme = localStorage.getItem("theme") || ""; } catch { /* storage can be turned off */ }
function setTheme(next) {
  theme = next in THEMES ? next : "";
  if (theme) document.documentElement.dataset.theme = theme; else delete document.documentElement.dataset.theme;
  $("theme").textContent = `Theme: ${(theme || "auto")}`;
  $("theme").setAttribute("aria-label", `${THEMES[theme]}. Change it`);
  $("theme").title = THEMES[theme];
}
setTheme(theme);
$("theme").addEventListener("click", () => {
  const all = Object.keys(THEMES);
  setTheme(all[(all.indexOf(theme) + 1) % all.length]);
  try { localStorage.setItem("theme", theme); } catch { /* it works until the page is closed */ }
});

// ---------------------------------------------------------------- drawing

function draw() {
  const [view, ...rest] = route();
  const waiting = open().length;
  $("count").textContent = waiting;
  $("count").hidden = !waiting;
  document.title = waiting ? `(${waiting}) agentcrux console` : "agentcrux console";
  const { overview: known, ...others } = state;
  // Without this, a refresh would close what is open and move the cursor for no reason.
  const now = JSON.stringify([view, rest, known, others, held && key(held.question), $("problem").hidden, Math.floor(Date.now() / 60_000)]);
  if (now === drawn) return;
  drawn = now;
  for (const link of document.querySelectorAll("nav a")) {
    const on = link.hash === `#${{ run: "runs", trace: "runs", add: "projects" }[view] || view}`;
    if (on) link.setAttribute("aria-current", "page"); else link.removeAttribute("aria-current");
  }
  const active = document.activeElement;
  const atEnd = toEnd || innerHeight + scrollY >= document.documentElement.scrollHeight - 60;
  const [id, from, to] = [active.id, active.selectionStart, active.selectionEnd];
  $("view").replaceChildren(...{ inbox, runs, run, trace, overview, cost, projects, add, chat }[view](...rest).filter(Boolean));
  if (id && $(id) && $("view").contains($(id))) {
    $(id).focus();
    try { $(id).setSelectionRange(from, to); } catch { /* a select has none */ }
  }
  if (view === "chat" && toWrite && $("draft")) { $("draft").focus(); toWrite = false; }
  if (view === "chat" && atEnd && state.chat) { scrollTo(0, document.documentElement.scrollHeight); toEnd = false; }
}

let toEnd = false;  // whether to show the newest message

addEventListener("hashchange", () => { Object.assign(state, { step: null, bad: "" }); toEnd = route()[0] === "chat"; if (!toEnd) scrollTo(0, 0); draw(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, 2000);
draw();
refresh();
