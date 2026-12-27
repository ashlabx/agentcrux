"""Builds the memory provider named in the config."""

from ..config import MemoryLayerConfig
from ..errors import UnknownProviderError
from .base import MemoryProvider
from .in_memory_provider import InMemoryMemoryProvider
from .sqlite_provider import SqliteMemoryProvider


def get_memory_provider(config: MemoryLayerConfig | None = None) -> MemoryProvider:
    """Build a memory provider. With no config, a SQLite file named memories.db
    in the current folder."""
    config = config or MemoryLayerConfig()
    if config.provider == "sqlite":
        return SqliteMemoryProvider(config.path)
    if config.provider == "in_memory":
        return InMemoryMemoryProvider()
    raise UnknownProviderError(
        f"Unknown memory.provider {config.provider!r}. Choose from: in_memory, sqlite"
    )
