"""The base class for providers that talk to a model."""

import asyncio
import json
import time
from abc import abstractmethod
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager, suppress
from typing import Any, ClassVar

from pydantic import ValidationError

from .._telemetry import agent_tag, in_own_context, workflow_tag
from ..config import LLMLayerConfig, Pricing
from ..errors import ConfigError, LLMOutputError
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider, Span
from .base import LLMProvider, LLMRequest, LLMResponse, StreamEvent, Usage


def _cost(usage: Usage, pricing: Pricing) -> float:
    def price(special: float | None) -> float:
        return pricing.input if special is None else special

    fresh = usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens
    return (
        fresh * pricing.input
        + usage.cache_read_tokens * price(pricing.cache_read)
        + usage.cache_write_tokens * price(pricing.cache_write)
        + usage.output_tokens * pricing.output
    ) / 1_000_000


def _parse_output(request: LLMRequest, response: LLMResponse) -> Any:
    if request.output_schema is None or response.stop_reason == "tool_use":
        return None
    if response.stop_reason != "stop":
        raise LLMOutputError(f"no usable output: the reply ended with {response.stop_reason!r}")
    try:
        if request.output_type is not None:
            return request.output_type.model_validate_json(response.text)
        return json.loads(response.text)
    except (ValidationError, ValueError) as exc:
        raise LLMOutputError(f"the reply doesn't match output_schema: {exc}") from exc


class _Recorder:
    """Telemetry for one call."""

    def __init__(self, backend: "LLMBackend", request: LLMRequest, span: Span) -> None:
        self._backend = backend
        self._request = request
        self._span = span
        self._start = time.perf_counter()
        self._waiting = True

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000, 2)

    def event(self, event: StreamEvent) -> StreamEvent:
        if self._waiting and event.text:
            self._waiting = False
            elapsed = self.elapsed_ms()
            self._span.set(time_to_first_text_ms=elapsed)
            self._backend.metrics.observe(
                "llm.time_to_first_text_ms", elapsed, **self._backend.tags
            )
        if event.response is None:
            return event
        return event.model_copy(update={"response": self.finish(event.response)})

    def finish(self, response: LLMResponse) -> LLMResponse:
        backend, usage = self._backend, response.usage
        cost = _cost(usage, backend.config.pricing) if backend.config.pricing else None
        response = response.model_copy(
            update={
                "provider": backend.name,
                "model": response.model or backend.tags["model"],
                "cost": cost,
            }
        )
        self._span.set(stop_reason=response.stop_reason, **usage.model_dump())
        for name, value in usage.model_dump().items():
            if value:
                backend.metrics.increment(f"llm.{name}", value, **backend.tags)
        if cost is not None:
            self._span.set(cost=cost)
            backend.metrics.increment("llm.cost", cost, **backend.tags)
        if backend.config.record_content:
            calls = [call.model_dump() for call in response.tool_calls]
            self._span.set(reply=response.text, reply_tool_calls=calls)
        try:
            output = _parse_output(self._request, response)
        except LLMOutputError as exc:
            exc.cost = cost
            raise
        return response.model_copy(update={"output": output})


class LLMBackend(LLMProvider):
    """Adds telemetry, cost and output parsing to a vendor's API.

    Subclasses set `name` and implement _complete(). They should also implement
    the other three methods where the vendor supports them; the defaults work,
    but run in a thread or deliver the reply in one piece.

    Vendor errors must be raised as LLMUnavailableError or LLMRequestError.
    """

    name: ClassVar[str]

    def __init__(
        self,
        config: LLMLayerConfig,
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

    def unpriced(self) -> list[str]:
        return [] if self.config.pricing else [self._tags["model"]]

    @property
    def model(self) -> str:
        if not self.config.model:
            raise ConfigError(f"llm.model is required for provider={self.name!r}")
        return self.config.model

    @abstractmethod
    def _complete(self, request: LLMRequest) -> LLMResponse: ...

    async def _acomplete(self, request: LLMRequest) -> LLMResponse:
        return await asyncio.to_thread(self._complete, request)

    def _stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        response = self._complete(request)
        yield StreamEvent(text=response.text, response=response)

    async def _astream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        events = self._stream(request)
        try:
            while (event := await asyncio.to_thread(next, events, None)) is not None:
                yield event
        finally:
            with suppress(ValueError):  # still running in its thread after a cancellation
                events.close()

    @contextmanager
    def _record(self, request: LLMRequest, *, streaming: bool) -> Iterator[_Recorder]:
        status = "error"
        start = time.perf_counter()
        try:
            with self.observability.start_span(
                "llm.call",
                **self.tags,
                **workflow_tag(),
                streaming=streaming,
                message_count=len(request.messages),
                tool_count=len(request.tools or []),
            ) as span:
                if self.config.record_content:
                    prompt = [
                        m.model_dump(include={"role", "content", "tool_calls"})
                        for m in request.messages
                    ]
                    span.set(system=request.system or "", prompt=prompt)
                yield _Recorder(self, request, span)
            status = "ok"
        finally:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            self.metrics.increment("llm.calls", status=status, **self.tags)
            self.metrics.observe("llm.duration_ms", elapsed, status=status, **self.tags)

    def call(self, request: LLMRequest) -> LLMResponse:
        with self._record(request, streaming=False) as recorder:
            return recorder.finish(self._complete(request))

    async def acall(self, request: LLMRequest) -> LLMResponse:
        with self._record(request, streaming=False) as recorder:
            return recorder.finish(await self._acomplete(request))

    def call_stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        with in_own_context(self._record(request, streaming=True)) as (context, recorder):
            events = self._stream(request)
            try:
                while (event := context.run(next, events, None)) is not None:
                    yield recorder.event(event)
            finally:
                events.close()

    async def acall_stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        with in_own_context(self._record(request, streaming=True)) as (_, recorder):
            events = self._astream(request)
            try:
                async for event in events:
                    yield recorder.event(event)
            finally:
                await events.aclose()
