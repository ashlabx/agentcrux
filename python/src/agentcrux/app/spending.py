"""The spending limits of a program, `max_cost` and `max_cost_per_day`."""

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
CREATE INDEX spending_task ON spending (task)
"""


class AppSpending(SpendingLimit):
    """Keeps what was spent in a file, as a task can wait for days or go on after a crash."""

    def __init__(self, path: Path, per_task: float | None, per_day: float | None) -> None:
        self._file = SqliteFile(path, schema=_SCHEMA, table="spending")
        self._per_task, self._per_day = per_task, per_day
        self._roots: dict[str, str] = {}

    def check(self) -> None:
        now = datetime.now()
        midnight = now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        with self._file.transaction() as db:
            (today,) = db.execute(
                "SELECT total(cost) FROM spending WHERE at >= ?", [midnight]
            ).fetchone()
            (task,) = db.execute(
                "SELECT total(cost) FROM spending WHERE task = ?", [self._task()]
            ).fetchone()
        if self._per_task is not None and task >= self._per_task:
            raise CostLimitError(
                f"stopped, as this task has cost {task:.4g}. The limit is max_cost = "
                f"{self._per_task:g} in agentcrux.toml"
            )
        if self._per_day is not None and today >= self._per_day:
            raise CostLimitError(
                f"stopped, as this program has cost {today:.4g} today. The limit is "
                f"max_cost_per_day = {self._per_day:g} in agentcrux.toml"
            )

    def add(self, cost: float) -> None:
        with self._file.transaction() as db:
            db.execute("INSERT INTO spending VALUES (?, ?, ?)", [time.time(), self._task(), cost])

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
