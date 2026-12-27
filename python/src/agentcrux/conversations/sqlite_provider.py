"""Conversations in a SQLite file. Several programs may use it at once.

The file isn't encrypted. A new one can be read only by your user, on systems
with Unix permissions.
"""

import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

from ..errors import ConfigError, ConversationConflictError
from ..llm import Message
from .base import Conversation, ConversationInfo, ConversationProvider

_FORMAT = 1
_SCHEMA = """
CREATE TABLE conversations (
    id TEXT PRIMARY KEY,
    version INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX conversations_by_time ON conversations (updated_at);
CREATE TABLE messages (
    conversation_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    message TEXT NOT NULL,
    PRIMARY KEY (conversation_id, position)
) WITHOUT ROWID;
"""


class SqliteConversationProvider(ConversationProvider):
    def __init__(self, path: str | Path = "conversations.db") -> None:
        if str(path) in ("", ":memory:"):
            raise ConfigError("SQLite needs a file; use provider='in_memory' to keep nothing")
        self._path = Path(path).expanduser().absolute()
        try:
            os.close(os.open(self._path, os.O_CREAT | os.O_RDWR, 0o600))
            with self._transaction() as db:
                self._prepare(db)
        except (OSError, sqlite3.Error) as exc:
            raise ConfigError(f"can't use {self._path} for conversations: {exc}") from exc

    def _prepare(self, db: sqlite3.Connection) -> None:
        found = db.execute("PRAGMA user_version").fetchone()[0]
        if found == _FORMAT:
            return
        if found or db.execute("SELECT 1 FROM sqlite_master").fetchone():
            raise ConfigError(
                f"{self._path} wasn't made by this version of agentcrux, so it was left alone"
            )
        for statement in _SCHEMA.split(";"):
            db.execute(statement)
        db.execute(f"PRAGMA user_version = {_FORMAT}")

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        # A connection per call keeps threads and programs out of each other's way.
        with closing(sqlite3.connect(self._path, timeout=30, isolation_level=None)) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def load(self, id: str) -> Conversation:
        with self._transaction() as db:
            row = db.execute("SELECT version FROM conversations WHERE id = ?", (id,)).fetchone()
            messages = _read(db, id)
        return Conversation(id, _parse(messages), row[0] if row else 0)

    def save(self, conversation: Conversation, messages: Sequence[Message]) -> None:
        id, version = conversation.id, conversation.version
        texts = [message.model_dump_json(exclude_defaults=True) for message in messages]
        now = datetime.now(UTC).isoformat(timespec="microseconds")
        with self._transaction() as db:
            row = db.execute("SELECT version FROM conversations WHERE id = ?", (id,)).fetchone()
            if (row[0] if row else 0) != version:
                raise ConversationConflictError(id)
            # Usually only the end is new, so the messages before it stay as they are.
            stored = _read(db, id)
            same = 0
            while same < min(len(stored), len(texts)) and stored[same] == texts[same]:
                same += 1
            db.execute(
                "DELETE FROM messages WHERE conversation_id = ? AND position >= ?", (id, same)
            )
            db.executemany(
                "INSERT INTO messages VALUES (?, ?, ?)",
                [(id, position, texts[position]) for position in range(same, len(texts))],
            )
            db.execute(
                "INSERT INTO conversations VALUES (?, ?, ?, ?) ON CONFLICT (id) DO UPDATE "
                "SET version = excluded.version, updated_at = excluded.updated_at",
                (id, version + 1, now, now),
            )
        conversation.messages = _parse(texts)
        conversation.version = version + 1

    def recent(self, limit: int = 50) -> list[ConversationInfo]:
        with self._transaction() as db:
            rows = db.execute(
                "SELECT id, created_at, updated_at, "
                "(SELECT count(*) FROM messages WHERE conversation_id = id) "
                "FROM conversations ORDER BY updated_at DESC LIMIT ?",
                (max(limit, 0),),
            ).fetchall()
        return [
            ConversationInfo(
                id=id,
                message_count=count,
                created_at=datetime.fromisoformat(created),
                updated_at=datetime.fromisoformat(updated),
            )
            for id, created, updated, count in rows
        ]

    def delete(self, id: str) -> bool:
        with self._transaction() as db:
            db.execute("DELETE FROM messages WHERE conversation_id = ?", (id,))
            return db.execute("DELETE FROM conversations WHERE id = ?", (id,)).rowcount > 0


def _read(db: sqlite3.Connection, id: str) -> list[str]:
    rows = db.execute(
        "SELECT message FROM messages WHERE conversation_id = ? ORDER BY position", (id,)
    )
    return [text for (text,) in rows]


def _parse(texts: Sequence[str]) -> list[Message]:
    return [Message.model_validate_json(text) for text in texts]
