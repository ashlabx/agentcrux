"""Memories that last as long as the program. Useful in tests."""

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .._sqlite import create
from ..embedding import EmbeddingProvider
from ..observability import ObservabilityProvider
from .sqlite_provider import SCHEMA, SqliteMemoryProvider


class InMemoryMemoryProvider(SqliteMemoryProvider):
    """Finds the same as SqliteMemoryProvider, but writes no file."""

    def __init__(
        self,
        *,
        embedding: EmbeddingProvider | None = None,
        observability: ObservabilityProvider | None = None,
    ) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        create(self._db, SCHEMA)
        self._use_embedding(embedding, observability)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._db
