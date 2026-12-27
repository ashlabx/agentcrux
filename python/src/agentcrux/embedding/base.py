"""The embedding interface: texts in, vectors out. Texts with a similar meaning
get similar vectors."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel


class Embeddings(BaseModel):
    vectors: list[list[float]]
    """One for each text, in the same order. Their length is always 1."""
    model: str = ""
    """Only vectors from the same model can be compared."""
    input_tokens: int | None = None
    """None if the vendor doesn't say."""
    cost: float | None = None
    """Set when the config has `price` and the vendor reports tokens."""


def similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """How close two vectors are in meaning: 1 is the same, and around 0 is
    unrelated. What counts as close differs from model to model."""
    return math.sumprod(a, b) if hasattr(math, "sumprod") else _sumprod(a, b)


def _sumprod(a: Sequence[float], b: Sequence[float]) -> float:
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


class EmbeddingProvider(ABC):
    """Anything that can turn texts into vectors.

        stored = embedding.embed(["Sam likes tea", "The deploy failed"])
        [wanted] = embedding.embed(["hot drinks"], query=True).vectors
        scores = [similarity(wanted, vector) for vector in stored.vectors]

    To add a vendor, subclass EmbeddingBackend, which handles telemetry and
    long lists.
    """

    @abstractmethod
    def embed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        """Get a vector for each text. There may be any number of texts, but none
        may be blank.

        Set `query` for what somebody is searching for, and leave it out for the
        texts to be found. Many models treat the two differently.
        """

    @abstractmethod
    async def aembed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        """Async version of embed()."""
