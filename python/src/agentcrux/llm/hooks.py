"""Run your own code before and after every LLM call."""

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator

from .._hooks import asettle, settle
from .base import LLMProvider, LLMRequest, LLMResponse, StreamEvent

BeforeCall = Callable[[LLMRequest], LLMRequest | None | Awaitable[LLMRequest | None]]
AfterCall = Callable[
    [LLMRequest, LLMResponse | None, Exception | None],
    LLMResponse | None | Awaitable[LLMResponse | None],
]


class HookedLLMProvider(LLMProvider):
    """Wraps any provider.

    `before(request)` may return a changed request, e.g. with private data
    removed, or raise to stop the call.

    `after(request, response, error)` gets the response or the error, and may
    return a changed response. In a stream, that changes only the final
    `response`, as the text has already been delivered. It isn't called for a
    stream the caller stops reading early.

    Both may be async functions if only the async methods are used.
    """

    def __init__(
        self,
        provider: LLMProvider,
        *,
        before: BeforeCall | None = None,
        after: AfterCall | None = None,
    ) -> None:
        self._provider = provider
        self._before = before or (lambda request: None)
        self._after = after or (lambda request, response, error: None)

    def unpriced(self) -> list[str]:
        return self._provider.unpriced()

    def call(self, request: LLMRequest) -> LLMResponse:
        request = settle(self._before(request)) or request
        try:
            response = self._provider.call(request)
        except Exception as exc:
            settle(self._after(request, None, exc))
            raise
        return settle(self._after(request, response, None)) or response

    async def acall(self, request: LLMRequest) -> LLMResponse:
        request = await asettle(self._before(request)) or request
        try:
            response = await self._provider.acall(request)
        except Exception as exc:
            await asettle(self._after(request, None, exc))
            raise
        return await asettle(self._after(request, response, None)) or response

    def call_stream(self, request: LLMRequest) -> Iterator[StreamEvent]:
        request = settle(self._before(request)) or request
        events = self._provider.call_stream(request)
        while True:
            try:
                event = next(events, None)
            except Exception as exc:
                settle(self._after(request, None, exc))
                raise
            if event is None:
                return
            if event.response is not None:
                changed = settle(self._after(request, event.response, None))
                event = StreamEvent(text=event.text, response=changed or event.response)
            yield event

    async def acall_stream(self, request: LLMRequest) -> AsyncIterator[StreamEvent]:
        request = await asettle(self._before(request)) or request
        events = self._provider.acall_stream(request)
        while True:
            try:
                event = await anext(events, None)
            except Exception as exc:
                await asettle(self._after(request, None, exc))
                raise
            if event is None:
                return
            if event.response is not None:
                changed = await asettle(self._after(request, event.response, None))
                event = StreamEvent(text=event.text, response=changed or event.response)
            yield event
