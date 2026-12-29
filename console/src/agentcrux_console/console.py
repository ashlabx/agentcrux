"""All projects together. One that can't be read doesn't get in the way of the others."""

import math
import secrets
import threading
import time
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any, TypeVar

from agentcrux import ConfigError, Message

from . import folders
from .runs import Runs
from .store import Project, Store
from .telemetry import Telemetry, midnight

T = TypeVar("T")
_LATE = 6000
"""Milliseconds after which a message should have been taken by its program."""


class Console:
    def __init__(self, store: Store, telemetry: Telemetry, *, currency: str = "$") -> None:
        self.currency = currency
        self.store = store
        self.telemetry = telemetry
        self._open: dict[Project, Runs] = {}
        self._locks: dict[Project, threading.Lock] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        for runs in self._open.values():
            runs.close()
        self._open.clear()

    def overview(self) -> dict[str, Any]:
        """The projects, and every question that waits for an answer, the oldest first."""
        projects, questions = [], []
        for project in self.store.projects():
            found, problem = self._try(project, Runs.questions)
            projects.append({"name": project.name, "place": project.place, "problem": problem})
            questions += [{**question, "project": project.name} for question in found or []]
        known = {project["name"] for project in projects}
        for name in self.telemetry.projects():
            if name not in known:
                projects.append({"name": name, "place": "", "problem": ""})
        questions.sort(key=lambda question: question["since"] or 0)
        return {"projects": projects, "questions": questions, "currency": self.currency}

    def runs(
        self,
        limit: int = 50,
        *,
        project: str = "",
        search: str = "",
        state: str = "",
        day: str = "",
    ) -> dict[str, Any]:
        """The newest runs of one or all projects: workflows, and agents outside one.

        `day` is like 2026-12-31. `cut` says that there were too many runs to look at all.
        """
        since, until = 0.0, math.inf
        if day:
            first = date.fromisoformat(day)
            since, until = midnight(first), midnight(first + timedelta(days=1))
        return self._runs(limit, project, search, state, since, until)

    def _runs(
        self, limit: int, project: str, search: str, state: str, since: float, until: float
    ) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        more = cut = False
        projects = self._connected()
        for name, one in projects.items():
            if project not in ("", name):
                continue
            if one:
                found, _ = self._try(
                    one,
                    lambda runs: runs.recent(
                        limit, search=search, state=state, since=since, until=until
                    ),
                )
                if found:
                    rows += [{**run, "kind": "workflow", "project": name} for run in found["runs"]]
                    more, cut = more or found["more"], cut or found["cut"]
            traces = self.telemetry.traces(name, since, min(until, 1e15))
            cut = cut or len(traces) > 1000
            rows += [
                {**trace, "project": name}
                for trace in traces[:1000]
                if state in ("", trace["state"])
                and search.lower() in f"{trace['id']} {trace['name']}".lower()
            ]
        rows.sort(key=lambda run: run["started"] or 0, reverse=True)
        shown = rows[:limit] + [run for run in rows[limit:] if run["state"] == "waiting"]
        for name in {run["project"] for run in shown if run["kind"] == "workflow"}:
            inside = [run for run in shown if (run["project"], run["kind"]) == (name, "workflow")]
            costs = self.telemetry.costs(name, [run["id"] for run in inside[:900]])
            for run in inside:
                run["cost"] = costs.get(run["id"])
        return {"runs": shown, "more": more or len(rows) > limit, "cut": cut}

    def run(self, project: str, id: str) -> dict[str, Any] | None:
        self._connected()
        found = self._with(self._project(project), lambda runs: runs.get(id))
        if not found:
            return None
        spans = self.telemetry.spans(project, workflow=id)
        _attach(found["columns"], spans)
        inner = self.telemetry.inner_costs(project, id)
        for node in (node for column in found["columns"] for node in column if node.get("child")):
            costs = [
                cost
                for workflow, cost in inner.items()
                if workflow == node["child"] or workflow.startswith(f"{node['child']}-")
            ]
            if costs:
                node["cost"] = sum(costs)
        cost = self.telemetry.costs(project, [id]).get(id)
        if cost is None and any(span["cost"] is not None for span in spans):  # an inner workflow
            cost = sum(span["cost"] or 0 for span in spans)
        if cost is not None:
            found["cost"] = cost  # unlike what the workflow knows, with replies before a crash
        logs = self.telemetry.logs(project, {span["trace"] for span in spans})
        return {**found, "project": project, "logs": logs}

    def trace(self, project: str, id: str) -> dict[str, Any] | None:
        """A run outside a workflow."""
        spans = self.telemetry.spans(project, trace=id)
        if not spans:
            return None
        logs = self.telemetry.logs(project, [id])
        return {"id": id, "project": project, "spans": spans, "logs": logs}

    def dashboard(self, days: int = 7, *, project: str = "") -> dict[str, Any]:
        days = min(max(days, 1), 366)
        since = midnight(date.today() - timedelta(days=days - 1))
        found = self._runs(1000, project, "", "", since, math.inf)
        runs = [run for run in found["runs"] if (run["started"] or 0) >= since]
        states = [run["state"] for run in runs]
        failures = [run for run in runs if run["state"] == "failed"][:5]
        for run in failures:
            if "error" not in run:
                workflow = self._with(
                    self._project(run["project"]), lambda runs, id=run["id"]: runs.error(id)
                )
                run["error"] = workflow
        return {
            **self.telemetry.spending(project, days),
            "runs": len(runs),
            "cut": found["cut"] or found["more"],
            "finished": states.count("finished"),
            "failed": states.count("failed"),
            "waiting": states.count("waiting"),
            "failures": failures,
        }

    def _connected(self) -> dict[str, Project | None]:
        """Every project by name, after its new traces were matched to its workflows. None for
        one that only sent traces."""
        projects: dict[str, Project | None] = dict.fromkeys(self.telemetry.projects())
        for project in self.store.projects():
            projects[project.name] = project
            self._try(
                project,
                lambda runs, name=project.name: self.telemetry.find_roots(name, runs.roots),
            )
        return projects

    def answer(
        self, project: str, workflow_id: str, question_id: str, reply: dict[str, Any]
    ) -> None:
        question = self._with(
            self._project(project), lambda runs: runs.answer(workflow_id, question_id, reply)
        )
        call = question["call"]
        self.store.save_answer(
            project, question["run"], question["asker"], call["name"], call["arguments"], reply
        )

    def answers(self) -> dict[str, Any]:
        return {"answers": self.store.answers()}

    def workflows(self) -> dict[str, list[dict[str, Any]]]:
        """The workflows of each project that can be read."""
        found = {p.name: self._try(p, Runs.workflows)[0] for p in self.store.projects()}
        return {name: workflows for name, workflows in found.items() if workflows is not None}

    def chat(self, id: str = "") -> dict[str, Any]:
        """The workflows to chat with, all chats, and one of them with its messages."""
        offers = []
        for project in self.store.projects():
            found, _ = self._try(project, Runs.offers)
            offers += [{**offer, "project": project.name} for offer in found or []]
        chat = None
        if messages := self.store.messages(id) if id else []:
            project, workflow = messages[0]["project"], messages[0]["workflow"]
            chat = {"id": id, "project": project, "workflow": workflow, "messages": messages}
            results = self._with(
                self._project(project), lambda runs: runs.results([m["run"] for m in messages])
            )
            gone = {"state": "", "queued": False, "reply": "", "error": ""}
            for message in messages:
                message.update(results.get(message["run"], gone))
            last = messages[-1]
            last["late"] = last["queued"] and time.time() * 1000 - last["at"] > _LATE
            if last["state"] in ("unfinished", "waiting"):
                run = self._with(self._project(project), lambda runs: runs.get(last["run"]))
                nodes = [node for column in run["columns"] for node in column] if run else []
                last["steps"] = [{"name": n["name"], "state": n["state"]} for n in nodes]
        return {"offers": offers, "chats": self.store.chats(), "chat": chat}

    def say(self, project: str, workflow: str, text: str, chat: str = "") -> dict[str, Any]:
        """Start a workflow with a message, in a new chat or as the next one in `chat`."""
        if not isinstance(text, str) or not (text := text.strip()):
            raise ConfigError("write a message first")

        def send(runs: Runs) -> str:
            offer = next((o for o in runs.offers() if o["name"] == workflow), None)
            if offer is None:
                raise ConfigError(f"{project} doesn't offer {workflow} for a chat")
            before = self.store.messages(chat) if chat else []
            if any((m["project"], m["workflow"]) != (project, workflow) for m in before):
                raise ConfigError("this chat is with another workflow")
            results = runs.results([message["run"] for message in before])
            if any(r["state"] in ("unfinished", "waiting") for r in results.values()):
                raise ConfigError("the last message is still being worked on")
            history = []
            for message in before:
                result = results.get(message["run"])
                if result and result["state"] == "finished" and result["reply"]:
                    history.append(Message.user(message["text"]))
                    history.append(Message(role="assistant", content=result["reply"]))
            id, run = chat or secrets.token_hex(8), f"{workflow}-{secrets.token_hex(3)}"
            self.store.save_message(id, project, workflow, text, run)
            try:
                runs.start(workflow, run, text, history if offer["history"] else None)
            except BaseException:
                self.store.remove_message(run)
                raise
            return id

        return {"id": self._with(self._project(project), send)}

    def cancel(self, project: str, run: str) -> None:
        self._with(self._project(project), lambda runs: runs.cancel(run))

    def look(self, place: str = "") -> dict[str, Any]:
        """What is in a folder. It starts next to the projects that are there already."""
        projects = self.store.projects()
        if not place:
            files = [Path(p.workflows) for p in projects if "://" not in p.workflows]
            near = [file.parent.parent for file in files if file.parent.parent.is_dir()]
            place = str(near[-1] if near else Path.home())
        found = folders.look(place)
        names = {project.workflows: project.name for project in projects}
        for one in found["found"] + [f for folder in found["folders"] for f in folder["found"]]:
            one["project"] = names.get(str(Path(one["file"]).resolve()), "")
        return found

    def add(self, file: str, name: str) -> dict[str, Any]:
        """Add a project that `look()` found."""
        if folders.runs_in(Path(file)) is None:
            raise ConfigError(f"there are no workflows in {file}")
        return {"name": self.store.add(file, name.strip() or None).name}

    def remove(self, name: str) -> None:
        """Stop showing a project. Its files stay as they are."""
        project = self._project(name)
        self.store.remove(name)
        with self._lock:
            lock = self._locks.setdefault(project, threading.Lock())
        with lock:
            if runs := self._open.pop(project, None):
                runs.close()

    def _project(self, name: str) -> Project:
        for project in self.store.projects():
            if project.name == name:
                return project
        raise ConfigError(f"there is no project called {name}")

    def _with(self, project: Project, work: Callable[[Runs], T]) -> T:
        with self._lock:
            lock = self._locks.setdefault(project, threading.Lock())
        with lock:
            if project not in self._open:
                self._open[project] = Runs(project.workflows, project.chats)
            return work(self._open[project])

    def _try(self, project: Project, work: Callable[[Runs], T]) -> tuple[T | None, str]:
        try:
            return self._with(project, work), ""
        except ConfigError as exc:
            return None, str(exc)
        except Exception as exc:  # whatever a broken or half-made database causes
            return None, f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"


def _attach(columns: list[list[dict[str, Any]]], spans: list[dict[str, Any]]) -> None:
    """Put the model and tool calls with the step that made them."""
    nodes = [node for column in columns for node in column if node["kind"] == "agent"]
    for span in spans:
        if span["name"] == "agent.run":
            continue
        same = [node for node in nodes if node["name"] == span["step"]]
        # A step that ran twice, or that a crash interrupted, has calls from before its record.
        node = next(
            (n for n in same if not n["spans"] or n["spans"][-1][1] + 1 >= span["started"]),
            same[-1] if same else None,
        )
        if node:
            node.setdefault("calls", []).append(span)
    for node in nodes:
        costs = [c["cost"] for c in node.get("calls", []) if c["cost"] is not None]
        if costs:
            node["cost"] = sum(costs)
