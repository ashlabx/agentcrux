"""Tries several providers in order, moving on when one is temporarily unavailable.

Only LLMUnavailableError moves on. A bad API key or invalid request is raised
at once, so that a mistake isn't hidden by a second provider answering. A stream
can't move on once it has produced text.

Each switch is recorded as an `llm.fallback` event and counted in the
`llm.fallbacks` metric. `response.provider` and `response.model` say who answered.
"""

from collections.abc import AsyncIterator, Iterator, Sequence

from ..errors import ConfigError, LLMUnavailableError
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider
from .base import LLMProvider, LLMRequest, LLMResponse, StreamEvent


def _label(provider: LLMProvider) -> str:
    tags = getattr(provider, "tags", None)
    return f"{tags['provider']}/{tags['model']}" if tags else type(provider).__name__


class FallbackLLMProvider(LLMProvider):
    def __init__(
        self,
        providers: Sequence[LLMProvider],
        *,
        observability: ObservabilityProvider | None = None,
        metrics: MetricsProvider | None = None,
    ) -> None:
        if not providers:
            raise ConfigError("fallback needs at least one provider")
        self._providers = list(providers)
        self._observability = observability or NoopObservabilityProvider()
        self._metrics = metrics or NoopMetricsProvider()

    def unpriced(self) -> list[str]:
        return [name for provider in self._providers for name in provider.unpriced()]

    def _failed(self, index: int, errors: list[LLMUnavailableError]) -> None:
        """Record a switch, or raise if there is nobody left to ask."""
        if index + 1 == len(self._providers):
            reasons = "; ".join(str(error) for error in errors)
            raise LLMUnavailableError(f"every provider is unavailable: {reasons}") from errors[-1]
        switch = {
            "failed": _label(self._providers[index]),
            "next": _label(self._providers[index + 1]),
        }
        self._observability.log_event(
            "llm.fallback", level="WARNING", error=str(errors[-1]), **switch
        )
        self._metrics.increment("llm.fallbacks", **switch)

    def call(self, request: LLMRequest) -> LLMResponse:
        errors: list[LLMUnavailableError] = []
        for index, provider in enumerate(self._providers):
            try:
                return provider.call(request)
            except LLMUnavailableError as exc:
                errors.append(exc)
            self._failed(index, errors)
        raise AssertionError("unreachable")

    async def acall(self, request: LLMRequest) -> LLMResponse:
        errors: list[LLMUnavailableError] = []
        for index, provider in enumerate(self._providers):
            try:
                return await provider.acall(request)
            except LLMUnavailableError as exc:
                errors.append(exc)
            self._failed(index, errors)
        raise AssertionError("unreachable")

    def call_stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        errors: list[LLMUnavailableError] = []
        for index, provider in enumerate(self._providers):
            started = False
            try:
                for event in provider.call_stream(request):
                    started = True
                    yield event
                return
            except LLMUnavailableError as exc:
                if started:
                    raise
                errors.append(exc)
            self._failed(index, errors)

    async def acall_stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        errors: list[LLMUnavailableError] = []
        for index, provider in enumerate(self._providers):
            started = False
            try:
                async for event in provider.acall_stream(request):
                    started = True
                    yield event
                return
            except LLMUnavailableError as exc:
                if started:
                    raise
                errors.append(exc)
            self._failed(index, errors)
