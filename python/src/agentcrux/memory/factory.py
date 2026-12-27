"""Builds the memory provider named in the config."""

from ..config import MemoryLayerConfig
from ..embedding import EmbeddingProvider, get_embedding_provider
from ..errors import UnknownProviderError
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import MemoryProvider
from .in_memory_provider import InMemoryMemoryProvider
from .sqlite_provider import SqliteMemoryProvider


def get_memory_provider(
    config: MemoryLayerConfig | None = None,
    *,
    embedding: EmbeddingProvider | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> MemoryProvider:
    """Build a memory provider. With no config, a SQLite file named memories.db
    in the current folder.

    To search by meaning, set `embedding` in the config, or pass a provider of
    your own. The telemetry is for the embedding calls that a search makes.
    """
    config = config or MemoryLayerConfig()
    if embedding is None and config.embedding is not None:
        embedding = get_embedding_provider(
            config.embedding, observability=observability, metrics=metrics
        )
    if config.provider == "sqlite":
        return SqliteMemoryProvider(config.path, embedding=embedding, observability=observability)
    if config.provider == "in_memory":
        return InMemoryMemoryProvider(embedding=embedding, observability=observability)
    raise UnknownProviderError(
        f"Unknown memory.provider {config.provider!r}. Choose from: in_memory, sqlite"
    )
