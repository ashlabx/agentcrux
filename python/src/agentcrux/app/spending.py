"""The spending limits of a program, `max_cost` and `max_cost_per_day`."""

import sqlite3
import time
from datetime import datetime
from pathlib import Path

from dbos import DBOS

from .._sqlite import SqliteFile
from ..errors import CostLimitError
from ..llm.spending import SpendingLimit

_SCHEMA = """
CREATE TABLE spending (at REAL NOT NULL, task TEXT, cost REAL NOT NULL);
CREATE INDEX spending_at ON spending (at);
CREATE INDEX spending_task ON spending (task);
CREATE TABLE raised (what TEXT PRIMARY KEY, max_cost REAL NOT NULL);
CREATE TABLE stopped (task TEXT PRIMARY KEY)
"""


class AppSpending(SpendingLimit):
    """Keeps what was spent in a file, as a task can wait for days or go on after a crash."""

    def __init__(self, path: Path, per_task: float | None, per_day: float | None) -> None:
        self._file = SqliteFile(path, schema=_SCHEMA, table="spending")
        self._per_task, self._per_day = per_task, per_day
        self._roots: dict[str, str] = {}

    def check(self) -> None:
        task = self._task()
        with self._file.transaction() as db:
            error = self._reached(db, task)
            if error and db.execute("SELECT 1 FROM stopped WHERE task = ?", [task]).fetchone():
                error.per = None  # a person has said no already
        if error:
            raise error

    def add(self, cost: float) -> None:
        task = self._task()
        with self._file.transaction() as db:
            db.execute("INSERT INTO spending VALUES (?, ?, ?)", [time.time(), task, cost])

    def go_on(self) -> None:
        """Allow as much again, counted from now. Does nothing if no limit is reached, as
        someone else may have allowed it by now, or a new day has begun."""
        task = self._task()
        with self._file.transaction() as db:
            while error := self._reached(db, task):
                what, more = f"task {task}", self._per_task
                if error.per == "day":
                    what, more = f"day {datetime.now().date()}", self._per_day
                db.execute(
                    "INSERT OR REPLACE INTO raised VALUES (?, ?)", [what, error.spent + (more or 0)]
                )

    def stop(self) -> None:
        """Don't ask about this task again."""
        with self._file.transaction() as db:
            db.execute("INSERT OR IGNORE INTO stopped VALUES (?)", [self._task()])

    def _reached(self, db: sqlite3.Connection, task: str | None) -> CostLimitError | None:
        now = datetime.now()
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        for per, limit, what, name, where, value in (
            ("task", self._per_task, f"task {task}", "max_cost", "task = ?", task),
            ("day", self._per_day, f"day {now.date()}", "max_cost_per_day", "at >= ?", midnight),
        ):
            if limit is None or (per == "task" and task is None):
                continue
            (spent,) = db.execute(
                f"SELECT total(cost) FROM spending WHERE {where}", [value]
            ).fetchone()
            raised = db.execute("SELECT max_cost FROM raised WHERE what = ?", [what]).fetchone()
            if spent >= (raised[0] if raised else limit):
                subject = "this task has cost" if per == "task" else "this program has cost"
                today = "" if per == "task" else " today"
                error = CostLimitError(
                    f"stopped, as {subject} {spent:.4g}{today}. The limit is {name} = {limit:g} "
                    "in agentcrux.toml"
                )
                error.per, error.spent, error.limit = per, spent, limit
                return error
        return None

    def _task(self) -> str | None:
        """The run that a person or another program started. The agents that it asks, and the
        ones that those ask, have runs of their own. None outside a workflow."""
        id = DBOS.workflow_id
        if id is None:
            return None
        if id not in self._roots:
            root = id
            while (run := DBOS.get_workflow_status(root)) and run.parent_workflow_id:
                root = run.parent_workflow_id
            self._roots[id] = root
        return self._roots[id]
