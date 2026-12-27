"""The base class for providers that talk to an embedding model."""

import asyncio
import math
import time
from abc import abstractmethod
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import ClassVar, NamedTuple

from .._telemetry import agent_tag
from ..config import EmbeddingLayerConfig
from ..errors import ConfigError, LLMOutputError
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider
from .base import EmbeddingProvider, Embeddings

# Vendors also limit the tokens in a request. A token is at least one byte.
_MAX_BATCH_BYTES = 250_000


class Batch(NamedTuple):
    """A vendor's answer to one request."""

    vectors: list[list[float]]
    input_tokens: int | None = None


class EmbeddingBackend(EmbeddingProvider):
    """Adds telemetry, cost and batching to a vendor's API.

    Subclasses set `name`, and `batch_size` to the most texts a request may
    have, and implement _embed(). They should also implement _aembed() where the
    vendor supports it; by default it runs _embed() in a thread.

    Vendor errors must be raised as LLMUnavailableError or LLMRequestError.
    """

    name: ClassVar[str]
    batch_size: int = 100

    def __init__(
        self,
        config: EmbeddingLayerConfig,
        *,
        observability: ObservabilityProvider | None = None,
        metrics: MetricsProvider | None = None,
    ) -> None:
        self.config = config
        self.observability = observability or NoopObservabilityProvider()
        self.metrics = metrics or NoopMetricsProvider()
        self._tags = {"provider": self.name, "model": config.model or self.name}

    @property
    def tags(self) -> dict[str, str]:
        return {**self._tags, **agent_tag()}

    @property
    def id(self) -> str:
        config = self.config
        parts = [self.name, config.model, config.dimensions, config.text_prefix]
        return "/".join(str(part or "") for part in parts).rstrip("/")

    @property
    def model(self) -> str:
        if not self.config.model:
            raise ConfigError(f"embedding.model is required for provider={self.name!r}")
        return self.config.model

    @abstractmethod
    def _embed(self, texts: list[str], query: bool) -> Batch: ...

    async def _aembed(self, texts: list[str], query: bool) -> Batch:
        return await asyncio.to_thread(self._embed, texts, query)

    def embed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        with self._record(texts, query) as (batches, answers):
            for batch in batches:
                answers.append(_checked(self._embed(batch, query), batch))
        return self._result(answers)

    async def aembed(self, texts: Sequence[str], *, query: bool = False) -> Embeddings:
        with self._record(texts, query) as (batches, answers):
            for batch in batches:
                answers.append(_checked(await self._aembed(batch, query), batch))
        return self._result(answers)

    def _batches(self, texts: Sequence[str], query: bool) -> Iterator[list[str]]:
        prefix = self.config.query_prefix if query else self.config.text_prefix
        batch: list[str] = []
        size = 0
        for text in texts:
            text = prefix + text
            length = len(text.encode(errors="replace"))
            if batch and (len(batch) == self.batch_size or size + length > _MAX_BATCH_BYTES):
                yield batch
                batch, size = [], 0
            batch.append(text)
            size += length
        if batch:
            yield batch

    @contextmanager
    def _record(
        self, texts: Sequence[str], query: bool
    ) -> Iterator[tuple[Iterator[list[str]], list[Batch]]]:
        if isinstance(texts, str):
            raise TypeError("embed() takes a list of texts, not a single string")
        if not all(text.strip() for text in texts):
            raise ValueError("a blank text can't be embedded")
        answers: list[Batch] = []
        status = "error"
        start = time.perf_counter()
        try:
            with self.observability.start_span(
                "embedding.call", **self.tags, text_count=len(texts), query=query
            ) as span:
                yield self._batches(texts, query), answers
                result = self._result(answers)
                if result.input_tokens is not None:
                    span.set(input_tokens=result.input_tokens)
                    self.metrics.increment(
                        "embedding.input_tokens", result.input_tokens, **self.tags
                    )
                if result.cost is not None:
                    span.set(cost=result.cost)
                    self.metrics.increment("embedding.cost", result.cost, **self.tags)
            status = "ok"
        finally:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            self.metrics.increment("embedding.calls", status=status, **self.tags)
            self.metrics.observe("embedding.duration_ms", elapsed, status=status, **self.tags)

    def _result(self, answers: list[Batch]) -> Embeddings:
        counts = [answer.input_tokens for answer in answers]
        tokens = None if None in counts else sum(counts)
        price = self.config.price
        return Embeddings(
            vectors=[vector for answer in answers for vector in answer.vectors],
            model=self.tags["model"],
            input_tokens=tokens,
            cost=None if price is None or tokens is None else tokens * price / 1_000_000,
        )


def _checked(answer: Batch, texts: list[str]) -> Batch:
    if len(answer.vectors) != len(texts):
        raise LLMOutputError(f"asked for {len(texts)} embeddings, but got {len(answer.vectors)}")
    return Batch([_unit(vector) for vector in answer.vectors], answer.input_tokens)


def _unit(vector: Sequence[float]) -> list[float]:
    length = math.hypot(*vector)
    return [value / length for value in vector] if length else list(vector)
