"""A SQLite file that several threads and programs may use at once.

The file isn't encrypted. A new one can be read only by your user, on systems
with Unix permissions.
"""

import os
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from .errors import ConfigError

_FORMAT = 1


class SqliteFile:
    """`schema` creates the tables of a new file, and `table` is one of them."""

    def __init__(self, path: str | Path, *, schema: str, table: str) -> None:
        if str(path) in ("", ":memory:"):
            raise ConfigError("SQLite needs a file; use provider='in_memory' to keep nothing")
        self._path = Path(path).expanduser().absolute()
        try:
            os.close(os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600))
            with self.transaction() as db:
                self._prepare(db, schema, table)
        except (OSError, sqlite3.Error) as exc:
            raise ConfigError(f"can't use {self._path} for {table}: {exc}") from exc

    def _prepare(self, db: sqlite3.Connection, schema: str, table: str) -> None:
        found = db.execute("PRAGMA user_version").fetchone()[0]
        tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master")}
        if found == _FORMAT and table in tables:
            return
        if found or tables:
            raise ConfigError(
                f"{self._path} wasn't made for {table} by this version of agentcrux, "
                "so it was left alone"
            )
        create(db, schema)
        db.execute(f"PRAGMA user_version = {_FORMAT}")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        # A connection per call keeps threads and programs out of each other's way.
        with closing(sqlite3.connect(self._path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")


def create(db: sqlite3.Connection, schema: str) -> None:
    # Unlike executescript(), this stays within the current transaction.
    for statement in schema.split(";"):
        db.execute(statement)
