"""Documents that last as long as the program. Useful in tests."""

import sqlite3
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager

from .._sqlite import create
from ..embedding import EmbeddingProvider
from ..llm import LLMProvider
from ..observability import ObservabilityProvider
from .readers import Reader
from .sqlite_provider import SCHEMA, BeforeStore, SqliteKnowledgeProvider


class InMemoryKnowledgeProvider(SqliteKnowledgeProvider):
    """Finds the same as SqliteKnowledgeProvider, but writes no file."""

    def __init__(
        self,
        *,
        embedding: EmbeddingProvider | None = None,
        llm: LLMProvider | None = None,
        readers: Mapping[str, Reader] | None = None,
        before_store: BeforeStore | None = None,
        observability: ObservabilityProvider | None = None,
    ) -> None:
        self._db = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._lock = threading.Lock()
        create(self._db, SCHEMA)
        self._set_up(embedding, llm, readers, before_store, observability)

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            yield self._db
