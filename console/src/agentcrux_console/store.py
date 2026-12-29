"""What the console itself remembers: the projects, and the answers given on its page."""

import json
import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from agentcrux import ConfigError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS projects (
    name TEXT PRIMARY KEY, workflows TEXT NOT NULL, chats TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY, at INTEGER NOT NULL, project TEXT NOT NULL, run TEXT NOT NULL,
    asker TEXT NOT NULL, tool TEXT NOT NULL, arguments TEXT NOT NULL, reply TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS messages (
    run TEXT PRIMARY KEY, chat TEXT NOT NULL, at INTEGER NOT NULL, project TEXT NOT NULL,
    workflow TEXT NOT NULL, text TEXT NOT NULL);
"""


@dataclass(frozen=True)
class Project:
    name: str
    workflows: str
    """The file that DBOS keeps workflows in, or its URL."""
    chats: str
    """The file with the agents' messages. It needn't exist."""

    @property
    def place(self) -> str:
        """Where it is, without the password that a URL can have."""
        if "://" not in self.workflows:
            return self.workflows
        url = urlsplit(self.workflows)
        return f"{url.scheme}://{url.hostname or ''}{url.path}"


class Store:
    """Keeps everything in one file, which only your user can read."""

    def __init__(self, home: str | Path) -> None:
        folder = Path(home).expanduser().absolute()
        self._path = folder / "console.db"
        try:
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.close(os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600))
            with self._database() as db:
                for statement in _SCHEMA.split(";"):
                    db.execute(statement)
                db.execute(
                    "INSERT OR IGNORE INTO settings VALUES ('secret', ?)",
                    (secrets.token_urlsafe(32),),
                )
                row = db.execute("SELECT value FROM settings WHERE name = 'secret'").fetchone()
        except (OSError, sqlite3.Error) as exc:
            raise ConfigError(f"can't use {self._path}: {exc}") from exc
        self.secret: str = row[0]
        """Stays the same, so that the page can be bookmarked."""

    def projects(self) -> list[Project]:
        with self._database() as db:
            rows = db.execute("SELECT name, workflows, chats FROM projects ORDER BY name")
            return [Project(*row) for row in rows]

    def add(self, place: str, name: str | None = None, chats: str | None = None) -> Project:
        """Remember a project. `place` is its folder, the file that DBOS uses, or a URL."""
        if "://" in place:
            if not name:
                raise ConfigError("give the project a name, with --name")
            workflows, folder = place, Path.cwd()
        else:
            path = Path(place).expanduser().resolve()
            file = path / "workflows.db" if path.is_dir() else path
            if not file.is_file():
                raise ConfigError(
                    f"there is no {file}; start the project once, or name the file that DBOS uses"
                )
            workflows, folder = str(file), file.parent
        file = Path(chats).expanduser().resolve() if chats else folder / "conversations.db"
        project = Project(name or folder.name, workflows, str(file))
        with self._database() as db:
            row = db.execute(
                "SELECT workflows FROM projects WHERE name = ?", (project.name,)
            ).fetchone()
            if row and row[0] != project.workflows:
                raise ConfigError(
                    f"there is another project called {project.name}; choose another name"
                )
            db.execute(
                "INSERT OR REPLACE INTO projects VALUES (?, ?, ?)",
                (project.name, project.workflows, project.chats),
            )
        return project

    def remove(self, name: str) -> None:
        """Forget a project. Its own files stay as they are."""
        with self._database() as db:
            if not db.execute("DELETE FROM projects WHERE name = ?", (name,)).rowcount:
                raise ConfigError(f"there is no project called {name}")

    def save_answer(
        self,
        project: str,
        run: str,
        asker: str,
        tool: str,
        arguments: dict[str, Any],
        reply: dict[str, Any],
    ) -> None:
        values = (project, run, asker, tool, json.dumps(arguments), json.dumps(reply))
        with self._database() as db:
            db.execute(
                "INSERT INTO answers (at, project, run, asker, tool, arguments, reply) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (int(time.time() * 1000), *values),
            )

    def answers(self, limit: int = 200) -> list[dict[str, Any]]:
        """The newest answers first."""
        names = ("at", "project", "run", "asker", "tool", "arguments", "reply")
        with self._database() as db:
            rows = db.execute(
                f"SELECT {', '.join(names)} FROM answers ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        found = [dict(zip(names, row, strict=True)) for row in rows]
        for answer in found:
            answer["arguments"] = json.loads(answer["arguments"])
            answer["reply"] = json.loads(answer["reply"])
        return found

    def save_message(self, chat: str, project: str, workflow: str, text: str, run: str) -> None:
        with self._database() as db:
            db.execute(
                "INSERT INTO messages VALUES (?, ?, ?, ?, ?, ?)",
                (run, chat, int(time.time() * 1000), project, workflow, text),
            )

    def remove_message(self, run: str) -> None:
        with self._database() as db:
            db.execute("DELETE FROM messages WHERE run = ?", (run,))

    def messages(self, chat: str) -> list[dict[str, Any]]:
        """What was written in a chat, the oldest first."""
        names = ("run", "at", "project", "workflow", "text")
        with self._database() as db:
            rows = db.execute(
                f"SELECT {', '.join(names)} FROM messages WHERE chat = ? ORDER BY rowid", (chat,)
            )
            return [dict(zip(names, row, strict=True)) for row in rows]

    def chats(self, limit: int = 100) -> list[dict[str, Any]]:
        """The chats with the newest messages first. A chat is called by its first message."""
        names = ("id", "project", "workflow", "at", "title")
        with self._database() as db:
            rows = db.execute(
                "SELECT chat, project, workflow, max(at), "
                "(SELECT substr(text, 1, 200) FROM messages AS m WHERE m.chat = messages.chat "
                "ORDER BY rowid LIMIT 1) "
                "FROM messages GROUP BY chat ORDER BY max(rowid) DESC LIMIT ?",
                (limit,),
            )
            return [dict(zip(names, row, strict=True)) for row in rows]

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        # A connection per call, as the command and the page use the file at the same time.
        with closing(sqlite3.connect(self._path, timeout=30)) as db, db:
            yield db
