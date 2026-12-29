"""All projects together. One that can't be read doesn't get in the way of the others."""

import threading
from collections.abc import Callable
from typing import Any, TypeVar

from agentcrux import ConfigError

from .runs import Runs
from .store import Project, Store

T = TypeVar("T")


class Console:
    def __init__(self, store: Store) -> None:
        self.store = store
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
        questions.sort(key=lambda question: question["since"] or 0)
        return {"projects": projects, "questions": questions}

    def runs(
        self, limit: int = 50, *, project: str = "", search: str = "", state: str = ""
    ) -> dict[str, Any]:
        """The newest runs of one or all projects."""
        rows, more = [], False
        for one in self.store.projects():
            if project not in ("", one.name):
                continue
            found, _ = self._try(one, lambda runs: runs.recent(limit, search=search, state=state))
            if found:
                rows += [{**run, "project": one.name} for run in found["runs"]]
                more = more or found["more"]
        rows.sort(key=lambda run: run["started"] or 0, reverse=True)
        waiting = [run for run in rows[limit:] if run["state"] == "waiting"]
        return {"runs": rows[:limit] + waiting, "more": more or len(rows) > limit}

    def run(self, project: str, id: str) -> dict[str, Any] | None:
        found = self._with(self._project(project), lambda runs: runs.get(id))
        return {**found, "project": project} if found else None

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
