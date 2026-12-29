"""Turns what DBOS and the agents saved into what the page shows."""

import base64
import json
import logging
import math
import pickletools
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from typing import Any

from agentcrux import (
    RUN_AGAIN,
    ConfigError,
    ConversationsLayerConfig,
    Edit,
    Message,
    Reject,
    Respond,
    get_conversation_provider,
)
from agentcrux.dbos import MARK, OFFER, DBOSClient, Question, answer, open_questions
from pydantic_core import to_jsonable_python

_LONGEST = 4_000
_SEARCHED = 1_000
_ENDED = {
    "SUCCESS": "finished",
    "ERROR": "failed",
    "MAX_RECOVERY_ATTEMPTS_EXCEEDED": "failed",
    "CANCELLED": "cancelled",
}
_GOES_ON = {"approve", "edit", "run_again"}
"""The answers after which a run_once() step runs."""
_ANSWERS = {
    "approve": set(),
    "decline": set(),
    "run_again": set(),
    "reject": {"reason"},
    "respond": {"text"},
    "edit": {"arguments"},
}


class Runs:
    """The workflows in one DBOS database.

    workflows    its file, or its URL
    chats        the file with the agents' messages. While there is none, the page doesn't
                 show what they did
    """

    def __init__(self, workflows: str, chats: str | None = None) -> None:
        if "://" not in workflows:
            file = Path(workflows).expanduser().absolute()
            if not file.is_file():
                raise ConfigError(f"there is no {file}; name the file that DBOS keeps workflows in")
            # DBOS would keep a broken file open, which Windows then locks.
            with closing(sqlite3.connect(file)) as db:
                db.execute("PRAGMA schema_version").fetchone()
            # In a URL, these two would mean something else.
            path = file.as_posix().replace("%", "%25").replace("?", "%3F")
            workflows = f"sqlite:///{path}"
        # It warns about each value that only the workflow's own program can read.
        logging.getLogger("dbos").setLevel(logging.ERROR)
        self.client = DBOSClient(system_database_url=workflows, lazy=True)
        try:
            self.client.check_connection()
        except Exception:
            self.client.destroy()
            raise
        self._chats = Path(chats).expanduser() if chats else None
        self.answered: set[tuple[str, str]] = set()
        """Questions that were answered here, but which the workflow hasn't noticed yet."""

    def close(self) -> None:
        self.client.destroy()

    def messages(self, conversation: str) -> list[Message]:
        """What an agent was told and said. Empty if its file isn't there, or not yet."""
        if self._chats is None or not self._chats.is_file():
            return []
        config = ConversationsLayerConfig(path=str(self._chats))
        return get_conversation_provider(config).load(conversation).messages

    def recent(
        self,
        limit: int = 50,
        *,
        search: str = "",
        state: str = "",
        since: float = 0,
        until: float = math.inf,
    ) -> dict[str, Any]:
        """The newest runs, and any older ones that wait for an answer.

        `search` looks for a part of the id or name, and `since` and `until` are milliseconds.
        With any of these, only the newest 1,000 runs are looked at.
        """
        chosen = bool(search or state or since or until < math.inf)
        waiting = {self._root(question.workflow_id) for question in self._questions()}
        most = _SEARCHED + 1 if chosen else limit + 1
        newest = self._workflows(limit=most, sort_desc=True, has_parent=False)
        found = newest[: _SEARCHED if chosen else limit]
        if older := waiting - {workflow.workflow_id for workflow in found}:
            found += self._workflows(workflow_ids=[*older], sort_desc=True)
        runs = [_summary(w, w.workflow_id in waiting) for w in found if w.name != OFFER]
        if chosen:
            words = search.lower()
            runs = [
                run
                for run in runs
                if state in ("", run["state"])
                and words in f"{run['id']} {run['name']}".lower()
                and since <= (run["started"] or 0) < until
            ]
            cut = len(newest) > _SEARCHED and (newest[-1].created_at or 0) >= since
            return {"runs": runs[:limit], "more": len(runs) > limit, "cut": cut}
        return {"runs": runs, "more": len(newest) > limit, "cut": False}

    def roots(self, ids: list[str]) -> dict[str, str]:
        """The outermost workflow around each of these. Unknown ones are left out."""
        parents: dict[str, str | None] = {}
        new = set(ids)
        while new:
            some = list(new)[:500]  # SQLite takes a limited number of values at once
            found = self._workflows(workflow_ids=some)
            parents.update({w.workflow_id: w.parent_workflow_id for w in found})
            new -= set(some)
            new |= {w.parent_workflow_id for w in found if w.parent_workflow_id} - parents.keys()
        result = {}
        for id in ids:
            if id in parents:
                root, seen = id, {id}
                while (parent := parents.get(root)) and parent not in seen:
                    seen.add(root := parent)
                result[id] = root
        return result

    def questions(self) -> list[dict[str, Any]]:
        """What waits for an answer, with what is known about it."""
        found = []
        for question in self._questions():
            root = self._root(question.workflow_id)
            run, inner = self.get(root), self.get(question.workflow_id)
            if run is None or inner is None:
                continue
            nodes = [node for column in inner["columns"] for node in column]
            node = next((n for n in nodes if n["state"] == "waiting"), None)
            trace = node.get("trace", []) if node else []
            asked = [part["text"] for part in trace if part["kind"] == "asked"]
            # What was said before the last request, as in a chat, isn't about this call.
            start = max((i for i, part in enumerate(trace) if part["kind"] == "asked"), default=0)
            said = [part["text"] for part in trace[start:] if part["kind"] == "said"]
            found.append(
                {
                    **_question(question),
                    "run": root,
                    "name": run["name"],
                    "since": node["spans"][-1][1] if node and node["spans"] else run["started"],
                    "asked": asked[-1] if asked else "",
                    "said": said[-1] if said else "",
                    "facts": [
                        {"name": n["name"], "text": n["output"]}
                        for column in run["columns"]
                        for n in column
                        if n["state"] == "done" and n["output"]
                    ],
                }
            )
        return found

    def get(self, id: str) -> dict[str, Any] | None:
        """One run with its steps. None if there is no such run."""
        found = self.client.list_workflows(workflow_ids=[id], load_input=False)
        if not found:
            return None
        workflow = found[0]
        asked = self._questions()
        questions = [q for q in asked if id in self._line(q.workflow_id)]
        steps = _Steps(self, {q.workflow_id for q in questions})
        columns = steps.read(self.client.list_workflow_steps(id))
        nodes = [node for column in columns for node in column]
        for node in nodes:
            if node["state"] == "waiting" and not questions:  # its program hasn't seen the answer
                node["state"] = "unfinished"
        costs = [node["cost"] for node in nodes if node.get("cost") is not None]
        events = [*steps.events]
        if workflow.created_at:
            events.insert(0, _event(workflow.created_at, "Run started"))
        summary = _summary(workflow, bool(questions))
        events.sort(key=lambda event: event["at"])
        if summary["ended"]:  # which can be on record as a moment before the last step
            events.append(_event(summary["ended"], f"Run {summary['state']}", bool(workflow.error)))
        return {
            **summary,
            "parent": workflow.parent_workflow_id,
            "output": show(workflow.output),
            "error": show_error(workflow.error),
            "columns": columns,
            "tool_calls": sum(
                part["kind"] == "tool" for node in nodes for part in node.get("trace", [])
            ),
            "cost": sum(costs) if costs else None,
            "questions": [_question(q) for q in questions],
            "answered": any(id in self._line(workflow_id) for workflow_id, _ in self.answered),
            "events": events,
        }

    def offers(self) -> list[dict[str, Any]]:
        """The workflows that can be started from here, as its program said when it started."""
        found = self.client.list_workflows(
            name=OFFER, status="SUCCESS", sort_desc=True, limit=1, load_input=False
        )
        return found[0].output if found else []

    def workflows(self) -> list[dict[str, Any]]:
        """Every workflow that is on offer or ran lately, those on offer first."""
        last: dict[str, Any] = {}
        for w in self._workflows(limit=_SEARCHED, sort_desc=True, has_parent=False):
            if w.name != OFFER:
                last.setdefault(w.name, w.created_at)
        offered = [{**offer, "offered": True} for offer in self.offers()]
        names = {offer["name"] for offer in offered}
        others = [{"name": n, "about": "", "offered": False} for n in sorted({*last} - names)]
        return [{**one, "last": last.get(one["name"])} for one in offered + others]

    def start(self, name: str, id: str, text: str, history: list[Message] | None) -> None:
        """Put a workflow in the queue. It runs once its program does."""
        more = {} if history is None else {"history": history}
        options = {"queue_name": OFFER, "workflow_name": name, "workflow_id": id}
        self.client.enqueue(options, text, **more)

    def cancel(self, id: str) -> None:
        """Take a workflow that hasn't started out of the queue."""
        if not any(_not_started(w) for w in self._workflows(workflow_ids=[id])):
            raise ConfigError("this has started already")
        self.client.cancel_workflow(id)

    def results(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """How far these runs are, and what they returned."""
        if not ids:
            return {}
        waiting = {self._root(question.workflow_id) for question in self._questions()}
        found = self.client.list_workflows(workflow_ids=ids, load_input=False)
        return {
            w.workflow_id: {
                "state": _summary(w, w.workflow_id in waiting)["state"],
                "queued": _not_started(w),
                "reply": show(w.output),
                "error": show_error(w.error),
            }
            for w in found
        }

    def error(self, id: str) -> str:
        found = self.client.list_workflows(workflow_ids=[id], load_input=False)
        return show_error(found[0].error) if found else ""

    def answer(self, workflow_id: str, question_id: str, reply: dict[str, Any]) -> dict[str, Any]:
        """Answer a question, and return it with the run it belongs to.

        ConfigError if it is no longer open, or if the reply doesn't fit.
        """
        kind = reply.get("type") if isinstance(reply, dict) else None
        if kind not in _ANSWERS or reply.keys() - {"type"} != _ANSWERS[kind]:
            raise ConfigError("this isn't an answer")
        for name, type_ in (("reason", str), ("text", str), ("arguments", dict)):
            if name in reply and not isinstance(reply[name], type_):
                raise ConfigError(f"{name} has the wrong type")
        for question in self._questions(workflow_id):
            if question.id == question_id:
                answer(question, _to_decision(reply), client=self.client)
                self.answered.add((workflow_id, question_id))
                return {**_question(question), "run": self._root(workflow_id)}
        raise ConfigError("this question has been answered already")

    def _questions(self, workflow_id: str | None = None) -> list[Question]:
        found = open_questions(workflow_id, client=self.client)
        if workflow_id is None:
            self.answered &= {(q.workflow_id, q.id) for q in found}
        return [q for q in found if (q.workflow_id, q.id) not in self.answered]

    def _workflows(self, **options: Any) -> list[Any]:
        return self.client.list_workflows(load_input=False, load_output=False, **options)

    def _line(self, id: str) -> list[str]:
        """The workflow, the one that started it, and so on."""
        line = [id]
        while found := self._workflows(workflow_ids=[line[-1]]):
            parent = found[0].parent_workflow_id
            if parent is None or parent in line:
                break
            line.append(parent)
        return line

    def _root(self, id: str) -> str:
        return self._line(id)[-1]


class _Steps:
    """Reads the steps of a workflow into columns. Steps in one column ran at the same time."""

    def __init__(self, runs: Runs, waiting: set[str]) -> None:
        self.runs = runs
        self.waiting = waiting
        self.events: list[dict[str, Any]] = []
        self.columns: list[list[dict[str, Any]]] = []
        self.current: dict[str, Any] | None = None
        """The agent or run_once() step that isn't done yet."""
        self.unanswered: list[dict[str, Any]] = []
        """The calls that it is asking about."""

    def read(self, steps: Iterable[Any]) -> list[list[dict[str, Any]]]:
        steps = list(steps)
        ids = [step["child_workflow_id"] for step in steps if step["child_workflow_id"]]
        children = (
            {w.workflow_id: w for w in self.runs.client.list_workflows(workflow_ids=ids)}
            if ids
            else {}
        )
        names = {step["function_id"]: step["function_name"] for step in steps}
        together = False
        for step in steps:
            name, output = step["function_name"], step["output"]
            before = names.get(step["function_id"] - 1)
            if name == "DBOS.setEvent":
                continue
            if name == "DBOS.getResult":
                together = False
                continue
            if name == "DBOS.recv" and self.unanswered:
                self._answer(step)
                continue
            if name == "DBOS.sleep" and before in (None, "DBOS.recv", "DBOS.getEvent"):
                continue  # the time limit of a wait
            if step["child_workflow_id"]:
                node = self._child(step, children.get(step["child_workflow_id"]))
                if together:
                    self.columns[-1].append(node)
                else:
                    self.columns.append([node])
                together = True
                continue
            together = False
            if isinstance(output, dict) and MARK in output:
                self._begin(step)
            elif self.current and self.current["name"] == name:
                self._go_on(step)
            else:
                self.columns.append([_node(step, "step")])
                self._failed(step)
        for column in self.columns:
            for node in column:
                if node["kind"] == "agent":
                    node["trace"] = self._trace(node)
        return self.columns

    def _child(self, step: Any, child: Any) -> dict[str, Any]:
        if child is None:  # it was deleted
            return {**_node(step, "workflow"), "child": None}
        state = _summary(child, child.workflow_id in self.waiting)
        return {
            **_node(step, "workflow"),
            "name": child.name,
            "state": "done" if state["state"] == "finished" else state["state"],
            "spans": [[state["started"], state["ended"]]] if state["ended"] else [],
            "output": show(child.output),
            "error": show_error(child.error),
            "child": child.workflow_id,
        }

    def _begin(self, step: Any) -> None:
        if step["output"][MARK] == "approval":  # of the run_once() step that follows
            call = step["output"]["question"]["call"]
            node = {**_node(step, "once"), "name": call["name"], "state": "waiting", "output": ""}
            self._asks(step, [call])
            self.current = node
            self.columns.append([node])
            return
        name = step["function_name"].removesuffix(".start")
        if self.current and self.current["name"] == name and self.current["kind"] == "once":
            self.current["state"] = "unfinished"  # it runs again
            return
        kind = "agent" if step["output"][MARK] == "agent" else "once"
        self.current = {**_node(step, kind), "name": name, "state": "unfinished", "output": ""}
        self.current["conversation"] = step["output"].get("conversation")
        self.current["spans"] = []
        self.columns.append([self.current])

    def _go_on(self, step: Any) -> None:
        node, output = self.current, step["output"]
        assert node is not None
        node["spans"].append([step["started_at_epoch_ms"], step["completed_at_epoch_ms"]])
        if step["error"] or not isinstance(output, dict):
            node.update(state="failed", error=show_error(step["error"]))
            self._failed(step)
            self.current = None
            return
        if output.get("cost") is not None:
            node["cost"] = (node.get("cost") or 0) + output["cost"]
        tokens = output.get("usage") or {}
        node["tokens"] = (
            node.get("tokens", 0) + tokens.get("input_tokens", 0) + tokens.get("output_tokens", 0)
        )
        asked = output.get("questions") or ([output["question"]] if "question" in output else [])
        if asked:
            node["state"] = "waiting"
            self._asks(step, [question["call"] for question in asked])
            return
        node.update(state="done", output=show(output.get("text", output.get("result"))))
        self.current = None

    def _asks(self, step: Any, calls: list[dict[str, Any]]) -> None:
        self.unanswered = calls
        for call in calls:
            why = "may have run already" if call["interrupted"] else "needs approval"
            self.events.append(_event(step["completed_at_epoch_ms"], f"{call['name']} {why}", True))

    def _answer(self, step: Any) -> None:
        call, reply = self.unanswered.pop(0), step["output"] or {}
        said = {
            "approve": "Approved",
            "edit": "Approved with changes",
            "decline": "Declined",
            "run_again": "Run it again",
            "reject": f"Declined: {reply.get('reason')}",
            "respond": f"Answered: {reply.get('text')}",
        }.get(reply.get("type"), "Answered")
        self.events.append(_event(step["completed_at_epoch_ms"], f"{call['name']}: {show(said)}"))
        node = self.current
        if node and not self.unanswered:
            node["state"] = "unfinished"
            if node["kind"] == "once" and reply.get("type") not in _GOES_ON:
                if reply.get("type") == "respond":
                    node.update(state="done", output=show(reply["text"]))
                else:
                    node.update(state="failed", error=show(said))
                self.current = None

    def _failed(self, step: Any) -> None:
        if step["error"]:
            self.events.append(
                _event(step["completed_at_epoch_ms"], f"{step['function_name']} failed", True)
            )

    def _trace(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        return trace(self.runs.messages(node["conversation"])) if node["conversation"] else []


def trace(messages: list[Message]) -> list[dict[str, Any]]:
    """What an agent was asked, did and said."""
    results = {}
    parts: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            part = results.get(message.tool_call_id)
            if part:
                state = "failed" if message.is_error else "done"
                part.update(state=state, text=show(message.content))
            continue
        if message.content:
            kind = "asked" if message.role == "user" else "said"
            parts.append({"kind": kind, "text": show(message.content)})
        started = {call.id for call in message.round.started} if message.round else set()
        waiting = {call.id for call in message.round.waiting} if message.round else set()
        for call in message.tool_calls:
            state = "started" if call.id in started else "new"
            state = "waiting" if call.id in waiting else state
            part = {"kind": "tool", "name": call.name, "arguments": call.arguments}
            part.update(state=state, text="")
            results[call.id] = part
            parts.append(part)
    return parts


def show(value: Any) -> str:
    """A value as text, shortened if it is long."""
    if value is None:
        return ""
    if isinstance(value, str):
        text = "(only the workflow's own program can read this)" if _is_pickle(value) else value
    else:
        text = json.dumps(to_jsonable_python(value, fallback=str), indent=2, ensure_ascii=False)
    if len(text) > _LONGEST:
        text = f"{text[:_LONGEST]}… ({len(text) - _LONGEST:,} more characters)"
    return text


def show_error(error: Any) -> str:
    if error is None:
        return ""
    return show(error) if isinstance(error, str) else show(f"{type(error).__name__}: {error}")


def _is_pickle(text: str) -> bool:
    """Whether DBOS couldn't read a value, and gives it as it was stored."""
    if not text.startswith("gA"):  # how every pickle begins, in base64
        return False
    try:
        for _ in pickletools.genops(base64.b64decode(text, validate=True)):
            pass
    except ValueError:
        return False
    return True


def _not_started(workflow: Any) -> bool:
    """Whether it is new. DBOS also queues a run for a moment to go on with it after a restart."""
    return workflow.status == "ENQUEUED" and not workflow.recovery_attempts


def _summary(workflow: Any, waiting: bool) -> dict[str, Any]:
    ended = _ENDED.get(workflow.status)
    return {
        "id": workflow.workflow_id,
        "name": workflow.name,
        "state": ended or ("waiting" if waiting else "unfinished"),
        "started": workflow.created_at,
        "ended": (workflow.completed_at or workflow.updated_at) if ended else None,
    }


def _node(step: Any, kind: str) -> dict[str, Any]:
    return {
        "id": step["function_id"],
        "name": step["function_name"],
        "kind": kind,
        "state": "failed" if step["error"] else "done",
        "spans": [[step["started_at_epoch_ms"], step["completed_at_epoch_ms"]]],
        "output": show(step["output"]),
        "error": show_error(step["error"]),
    }


def _question(question: Question) -> dict[str, Any]:
    call = {**question.call.model_dump(), "interrupted": question.call.interrupted}
    return {**asdict(question), "call": call}


def _to_decision(reply: dict[str, Any]) -> Any:
    match reply["type"]:
        case "edit":
            return Edit(reply["arguments"])
        case "reject":
            return Reject(reply["reason"])
        case "respond":
            return Respond(reply["text"])
        case "run_again":
            return RUN_AGAIN
    return reply["type"] == "approve"


def _event(at: int | None, text: str, alert: bool = False) -> dict[str, Any]:
    return {"at": at or 0, "text": text, "alert": alert}
