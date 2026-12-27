"""Run your own code before and after every call to an embedding provider."""

from collections.abc import Sequence

from .._hooks import Hooked
from ..errors import ConfigError
from .base import EmbeddingProvider, Embeddings


class HookedEmbeddingProvider(Hooked, EmbeddingProvider):
    """Wraps any provider. See Hooked for what `before` and `after` may do.

    Hooks may change the texts and the vectors, but not how many there are.
    """

    @property
    def id(self) -> str:
        return self._provider.id

    def embed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        return _checked(self._run("embed", texts=texts, query=query), texts)

    async def aembed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        return _checked(await self._arun("embed", texts=texts, query=query), texts)


def _checked(result: Embeddings, texts: Sequence[str]) -> Embeddings:
    if len(result.vectors) != len(texts):
        raise ConfigError(f"hooks turned {len(texts)} texts into {len(result.vectors)} vectors")
    return result
