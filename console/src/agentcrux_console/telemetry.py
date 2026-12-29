"""Keeps the traces that programs send, for the runs and the dashboards.

A program sends its spans when they end, so a run that is still busy is only there in part.
"""

import json
import math
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from agentcrux import ConfigError
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

_LONGEST = 20_000
_HOUR = 3600.0
# `workflow` is the one that ran the agent. `root` is the outermost one around it, which is
# only known once the project's workflows have been asked. A trace without it is a run itself.
_SCHEMA = """
CREATE TABLE IF NOT EXISTS spans (
    trace TEXT NOT NULL, id TEXT NOT NULL, parent TEXT NOT NULL, project TEXT NOT NULL,
    name TEXT NOT NULL, started REAL NOT NULL, ended REAL NOT NULL, error TEXT NOT NULL,
    workflow TEXT NOT NULL, root TEXT, step TEXT NOT NULL, agent TEXT NOT NULL,
    model TEXT NOT NULL, tool TEXT NOT NULL, cost REAL, input_tokens INTEGER,
    output_tokens INTEGER, attributes TEXT NOT NULL, PRIMARY KEY (trace, id));
CREATE INDEX IF NOT EXISTS spans_by_time ON spans (started);
CREATE INDEX IF NOT EXISTS spans_by_root ON spans (project, root);
CREATE INDEX IF NOT EXISTS spans_by_workflow ON spans (project, workflow);
CREATE TABLE IF NOT EXISTS logs (
    trace TEXT NOT NULL, span TEXT NOT NULL, project TEXT NOT NULL, at REAL NOT NULL,
    level TEXT NOT NULL, text TEXT NOT NULL, attributes TEXT NOT NULL,
    UNIQUE (trace, span, at, text, attributes));
CREATE INDEX IF NOT EXISTS logs_by_time ON logs (at)
"""
_RUN = "project, coalesce(root, trace)"
_DETAILS = (
    "trace, id, parent, name, started, ended, error, workflow, step, agent, model, tool, cost, "
    "input_tokens, output_tokens, attributes"
)


def midnight(day: date) -> float:
    """When a day begins on this computer, in milliseconds."""
    return datetime(day.year, day.month, day.day).timestamp() * 1000


class Telemetry:
    """`keep_days` is how long a trace is kept."""

    def __init__(self, home: str | Path, *, keep_days: int = 30) -> None:
        self._path = Path(home).expanduser().absolute() / "telemetry.db"
        self._keep = keep_days
        self._cleaned = 0.0
        self._lock = threading.Lock()
        try:
            self._path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.close(os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600))
            with self._database() as db:
                db.execute("PRAGMA journal_mode = WAL")  # reading doesn't wait for writing
                for statement in _SCHEMA.split(";"):
                    db.execute(statement)
        except (OSError, sqlite3.Error) as exc:
            raise ConfigError(f"can't use {self._path}: {exc}") from exc
        self._clean()

    # --- receiving

    def add_traces(self, body: bytes) -> None:
        """Store what an OpenTelemetry exporter sent. ConfigError if it can't be read."""
        rows = []
        for source in _parse(ExportTraceServiceRequest, body).resource_spans:
            project = _project(source.resource)
            for scope in source.scope_spans:
                rows += [_span(project, span) for span in scope.spans]
        with self._database() as db:
            # A program sends the same span again if it got no reply the first time.
            db.executemany(
                f"INSERT OR IGNORE INTO spans (project, {_DETAILS}) VALUES ({', '.join('?' * 17)})",
                rows,
            )
        self._clean()

    def add_logs(self, body: bytes) -> None:
        rows = []
        for source in _parse(ExportLogsServiceRequest, body).resource_logs:
            project = _project(source.resource)
            for scope in source.scope_logs:
                for log in scope.log_records:
                    at = (log.time_unix_nano or log.observed_time_unix_nano) / 1e6
                    text, attributes = _value(log.body), _attributes(log.attributes)
                    text = text if isinstance(text, str) else json.dumps(text)
                    level = log.severity_text or _level(log.severity_number)
                    ids = (log.trace_id.hex(), log.span_id.hex(), project)
                    rows.append((*ids, at, level, text, json.dumps(attributes)))
        with self._database() as db:
            db.executemany("INSERT OR IGNORE INTO logs VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        self._clean()

    def _clean(self) -> None:
        """Delete what is too old, at most once an hour."""
        with self._lock:
            if time.monotonic() - self._cleaned < _HOUR and self._cleaned:
                return
            self._cleaned = time.monotonic()
        end = midnight(date.today() - timedelta(days=self._keep))
        with self._database() as db:
            db.execute("DELETE FROM spans WHERE started < ?", (end,))
            db.execute("DELETE FROM logs WHERE at < ?", (end,))

    def find_roots(self, project: str, find: Callable[[list[str]], dict[str, str]]) -> None:
        """Connect new traces of a project to its workflows. `find` gives the outermost
        workflow of each id that it knows."""
        with self._database() as db:
            rows = db.execute(
                "SELECT DISTINCT workflow FROM spans "
                "WHERE project = ? AND root IS NULL AND workflow != ''",
                (project,),
            )
            ids = [id for (id,) in rows]
        if not ids:
            return
        found = [(root, project, id) for id, root in find(ids).items()]
        with self._database() as db:
            db.executemany(
                "UPDATE spans SET root = ? WHERE project = ? AND root IS NULL AND workflow = ?",
                found,
            )

    # --- runs

    def projects(self) -> list[str]:
        """The names under which programs sent something."""
        with self._database() as db:
            rows = db.execute("SELECT DISTINCT project FROM spans ORDER BY project")
            return [name for (name,) in rows]

    def traces(self, project: str, since: float, until: float) -> list[dict[str, Any]]:
        """The runs that aren't part of a workflow, the newest first."""
        with self._database() as db:
            rows = db.execute(
                "SELECT trace, min(started), max(ended), sum(cost), "
                "max(CASE WHEN parent = '' THEN name END), "
                "max(CASE WHEN parent = '' THEN agent END), "
                "max(CASE WHEN parent = '' THEN error END) "
                "FROM spans WHERE root IS NULL AND project = ? AND started >= ? AND started < ? "
                "GROUP BY trace ORDER BY min(started) DESC LIMIT 1001",
                (project, since, until),
            ).fetchall()
        return [
            {
                "id": trace,
                "name": agent or name or "",
                "kind": "trace",
                "state": "unfinished" if name is None else "failed" if error else "finished",
                "started": started,
                "ended": ended if name is not None else None,
                "cost": cost,
                "error": error or "",
            }
            for trace, started, ended, cost, name, agent, error in rows
        ]

    def costs(self, project: str, roots: Iterable[str]) -> dict[str, float]:
        """What workflows cost, by the id of the outermost one. Unknown ones are left out."""
        roots = list(roots)
        marks = ", ".join("?" * len(roots))
        with self._database() as db:
            rows = db.execute(
                f"SELECT root, sum(cost) FROM spans WHERE project = ? AND root IN ({marks}) "
                "GROUP BY root HAVING sum(cost) IS NOT NULL",
                (project, *roots),
            )
            return dict(rows.fetchall())

    def inner_costs(self, project: str, id: str) -> dict[str, float]:
        """What the workflows cost that a workflow started, by id. DBOS makes their ids of its."""
        with self._database() as db:
            rows = db.execute(
                "SELECT workflow, sum(cost) FROM spans WHERE project = ? AND workflow > ? "
                "AND workflow < ? GROUP BY workflow HAVING sum(cost) IS NOT NULL",
                (project, f"{id}-", f"{id}."),  # "." is what follows "-"
            )
            return dict(rows.fetchall())

    def spans(self, project: str, *, trace: str = "", workflow: str = "") -> list[dict[str, Any]]:
        """Everything in one trace that isn't part of a workflow, or in one workflow."""
        where = "trace = ? AND root IS NULL" if trace else "workflow = ?"
        with self._database() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                f"SELECT {_DETAILS} FROM spans WHERE project = ? AND {where} "
                # A coarse clock gives several the same start. They arrive in the order they ended.
                "ORDER BY started, parent != '', rowid LIMIT 2000",
                (project, trace or workflow),
            ).fetchall()
        return [{**dict(row), "attributes": json.loads(row["attributes"])} for row in rows]

    def logs(self, project: str, traces: Iterable[str]) -> list[dict[str, Any]]:
        traces = list(traces)[:900]
        marks = ", ".join("?" * len(traces))
        with self._database() as db:
            db.row_factory = sqlite3.Row
            rows = db.execute(
                "SELECT at, level, text, span, attributes FROM logs "
                f"WHERE project = ? AND trace IN ({marks}) ORDER BY at LIMIT 1000",
                (project, *traces),
            ).fetchall()
        return [{**dict(row), "attributes": json.loads(row["attributes"])} for row in rows]

    # --- dashboards

    def spending(self, project: str, days: int) -> dict[str, Any]:
        """What the models cost in the last days, today included. "" is every project."""
        first = date.today() - timedelta(days=days - 1)
        where = "started >= ? AND started < ? AND model != '' AND (? = '' OR project = ?)"
        values = (midnight(first), midnight(date.today() + timedelta(days=1)), project, project)
        with self._database() as db:

            def rows(what: str, rest: str = "") -> list[Any]:
                return db.execute(
                    f"SELECT {what} FROM spans WHERE {where} {rest}", values
                ).fetchall()

            def by(what: str) -> list[dict[str, Any]]:
                found = rows(f"{what}, sum(cost), count(*)", "GROUP BY 1 ORDER BY 2 DESC, 3 DESC")
                return [{"name": name, "cost": cost, "calls": n} for name, cost, n in found]

            ((spent, calls, failed, unpriced, tokens_in, tokens_out),) = rows(
                "sum(cost), count(*), count(nullif(error, '')), "
                "sum(cost IS NULL AND error = ''), sum(input_tokens), sum(output_tokens)"
            )
            daily = {
                day: (cost, count)
                for day, cost, count in rows(
                    "date(started / 1000, 'unixepoch', 'localtime'), sum(cost), count(*)",
                    "GROUP BY 1",
                )
            }
            costly = rows(
                f"{_RUN}, max(root IS NOT NULL), sum(cost)",
                f"GROUP BY {_RUN} HAVING sum(cost) > 0 ORDER BY 4 DESC LIMIT 5",
            )
            result = {
                "spent": spent,
                "calls": calls,
                "failed_calls": failed,
                "unpriced": unpriced or 0,
                "input_tokens": tokens_in or 0,
                "output_tokens": tokens_out or 0,
                "by_model": by("model"),
                "by_project": by("project"),
                "by_agent": by("coalesce(nullif(agent, ''), step)"),
            }
        all_days = [(first + timedelta(days=n)).isoformat() for n in range(days)]
        result["days"] = [
            {"day": day, "cost": daily.get(day, (None, 0))[0], "calls": daily.get(day, (0, 0))[1]}
            for day in all_days
        ]
        result["costly"] = [
            {"project": name, "id": id, "kind": "workflow" if inside else "trace", "cost": cost}
            for name, id, inside, cost in costly
        ]
        return result

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self._path, timeout=30)) as db, db:
            yield db


def _parse(kind: Any, body: bytes) -> Any:
    try:
        return kind.FromString(body)
    except DecodeError as exc:
        raise ConfigError("this isn't OpenTelemetry data") from exc


def _project(resource: Any) -> str:
    return str(_attributes(resource.attributes).get("service.name") or "unknown")


def _span(project: str, span: Any) -> tuple[Any, ...]:
    attributes = _attributes(span.attributes)

    def text(name: str) -> str:
        return str(attributes.pop(name, ""))

    def number(name: str) -> float | None:
        value = attributes.pop(name, None)
        return value if type(value) in (int, float) and abs(value) < 1e15 else None

    error = ""
    if span.status.code == span.status.STATUS_CODE_ERROR:
        error = span.status.message[:_LONGEST] or "failed"
    elif attributes.get("status", "ok") != "ok":  # a tool that failed, which the agent was told
        error = str(attributes["status"])
    return (
        project,
        span.trace_id.hex(),
        span.span_id.hex(),
        span.parent_span_id.hex(),
        span.name,
        span.start_time_unix_nano / 1e6,
        span.end_time_unix_nano / 1e6,
        error,
        text("workflow"),
        text("step"),
        text("agent"),
        text("model"),
        text("tool"),
        number("cost"),
        number("input_tokens"),
        number("output_tokens"),
        json.dumps(attributes),
    )


def _attributes(pairs: Any) -> dict[str, Any]:
    return {pair.key: _value(pair.value) for pair in pairs}


def _value(value: Any) -> Any:
    """An OpenTelemetry value as plain data, shortened if it is long."""
    kind = value.WhichOneof("value")
    if kind == "string_value":
        text = value.string_value
        return text if len(text) <= _LONGEST else f"{text[:_LONGEST]}… (shortened)"
    if kind == "array_value":
        return [_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return _attributes(value.kvlist_value.values)
    if kind == "double_value" and not math.isfinite(value.double_value):
        return str(value.double_value)  # JSON has no such numbers
    if kind in ("bool_value", "int_value", "double_value"):
        return getattr(value, kind)
    return "" if kind is None else f"({kind.removesuffix('_value')})"


def _level(number: int) -> str:
    names = {1: "DEBUG", 9: "INFO", 13: "WARNING", 17: "ERROR", 21: "CRITICAL"}
    return next((names[start] for start in sorted(names, reverse=True) if number >= start), "INFO")
