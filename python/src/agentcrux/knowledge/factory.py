"""Builds the knowledge provider named in the config."""

from collections.abc import Mapping

from ..config import KnowledgeLayerConfig
from ..embedding import EmbeddingProvider, get_embedding_provider
from ..errors import UnknownProviderError
from ..llm import LLMProvider
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import KnowledgeProvider
from .in_memory_provider import InMemoryKnowledgeProvider
from .readers import Reader
from .sqlite_provider import SqliteKnowledgeProvider


def get_knowledge_provider(
    config: KnowledgeLayerConfig | None = None,
    *,
    embedding: EmbeddingProvider | None = None,
    llm: LLMProvider | None = None,
    readers: Mapping[str, Reader] | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> KnowledgeProvider:
    """Build a knowledge provider. With no config, a SQLite file named knowledge.db
    in the current folder.

    embedding  searches by meaning. Pass a provider, or set it in the config
    llm        reads images and scanned pages, with a call for each. It must
               accept images. Without it, they are skipped
    readers    functions that read more kinds of files, e.g. {".log": read_log}.
               Each is given the file's bytes and returns a list of Section
    """
    config = config or KnowledgeLayerConfig()
    if embedding is None and config.embedding is not None:
        embedding = get_embedding_provider(
            config.embedding, observability=observability, metrics=metrics
        )
    if config.provider == "sqlite":
        return SqliteKnowledgeProvider(
            config.path,
            embedding=embedding,
            llm=llm,
            readers=readers,
            observability=observability,
        )
    if config.provider == "in_memory":
        return InMemoryKnowledgeProvider(
            embedding=embedding, llm=llm, readers=readers, observability=observability
        )
    raise UnknownProviderError(
        f"Unknown knowledge.provider {config.provider!r}. Choose from: in_memory, sqlite"
    )
