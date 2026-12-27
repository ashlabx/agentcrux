"""The context interface: keeps what is sent to a model within a size.

Nothing is removed from the messages themselves. A trim leaves a mark on the last
message, and from then on the model is sent only what the mark says to keep. As
the mark is saved with the messages, a trim happens once, not on every call.
"""

import json
import string
from abc import ABC, abstractmethod
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field

from ..errors import ConfigError
from ..llm import Cut, LLMProvider, LLMResponse, Message, Tool
from ..llm.base import last_cut, sent_messages, without_thinking
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider, Span

_LETTERS = (string.ascii_letters + string.whitespace).encode()
_NOT_ASCII = bytes(range(128, 256))
# Images are billed by their dimensions; this is about right for a large photo.
_IMAGE_TOKENS = 2_000
# Vendors wrap each message in a few tokens of their own.
_MESSAGE_TOKENS = 5


def text_tokens(text: str) -> int:
    """An estimate, within about 20% of Claude's own count for prose, code, JSON
    and logs in most languages. It is too low for base64 and emoji. Many other
    models use fewer tokens for the same text."""
    data = text.encode(errors="replace")
    rest = data.translate(None, _LETTERS)  # digits and symbols take the most tokens
    symbols = len(rest.translate(None, _NOT_ASCII))
    return int((len(data) - symbols) / 3 + symbols * 0.8) + 1


def message_tokens(message: Message) -> int:
    """An estimate of what sending `message` costs."""
    said = message.content
    if message.tool_calls:
        said += json.dumps([call.model_dump(mode="json") for call in message.tool_calls])
    size = text_tokens(said)
    if message.native is not None:
        size = max(size, text_tokens(message.native.model_dump_json()))
    return size + _MESSAGE_TOKENS + _IMAGE_TOKENS * len(message.images)


def split_texts(texts: Iterable[str], max_tokens: int) -> Iterator[list[str]]:
    """Group texts into parts of about `max_tokens`. A text longer than that is split."""
    part: list[str] = []
    size = 0
    for text in texts:
        # No text takes much more than a token per character.
        for piece in (text[i : i + max_tokens] for i in range(0, len(text), max_tokens)):
            length = text_tokens(piece)
            if part and size + length > max_tokens:
                yield part
                part, size = [], 0
            part.append(piece)
            size += length
    if part:
        yield part


@dataclass(frozen=True)
class Trimmed:
    """The outcome of trim()."""

    messages: list[Message]
    """The whole conversation. Send this to the model, and save it."""
    responses: list[LLMResponse] = field(default_factory=list)
    """The model's replies to any calls made along the way."""


class ContextProvider(ABC):
    """Decides what the model is sent once a conversation is too long.

    max_tokens   trim when a request is larger than this
    keep_tokens  how large it may be afterwards; half of max_tokens by default.
                 A lower number means fewer trims, each of which costs a
                 vendor's prompt cache

    Sizes are estimates. Leave room below the model's own limit for them to be
    wrong, and for the reply.

    Whole turns are kept where possible, newest first. A turn too long for that
    keeps its question and its latest tool calls. A tool call is never separated
    from its result.

    To add a provider, implement summarize().
    """

    summary_tokens = 0
    """Room to leave for a summary."""

    def __init__(
        self,
        max_tokens: int,
        keep_tokens: int | None = None,
        *,
        llm: LLMProvider | None = None,
        observability: ObservabilityProvider | None = None,
        metrics: MetricsProvider | None = None,
    ) -> None:
        self.max_tokens = max_tokens
        self.keep_tokens = max_tokens // 2 if keep_tokens is None else keep_tokens
        if not 0 < self.keep_tokens < self.max_tokens:
            raise ConfigError("context needs 0 < keep_tokens < max_tokens")
        self.llm = llm
        self.observability = observability or NoopObservabilityProvider()
        self.metrics = metrics or NoopMetricsProvider()

    @abstractmethod
    def summarize(
        self, summary: str, messages: list[Message]
    ) -> Generator[tuple[str, str], LLMResponse, str]:
        """Return the text that stands for `messages` from now on, or "" for none.

        `summary` is the text from the trim before, which this one replaces. To
        ask the model something, yield (system, prompt); that gives its reply.
        """

    def trim(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
    ) -> Trimmed:
        """Shorten what the model is sent, if it's too long. `system` and `tools`
        are only measured."""
        plan = self._plan(messages, system, tools)
        if plan is None:
            return Trimmed(list(messages))
        with self._record(plan) as responses:
            steps = self.summarize(plan.summary, plan.dropped)
            try:
                question = next(steps)
                while True:
                    responses.append(self.llm.complete(question[1], system=question[0]))
                    question = steps.send(responses[-1])
            except StopIteration as stop:
                plan.summary = stop.value
        return Trimmed(plan.result(), responses)

    async def atrim(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
    ) -> Trimmed:
        """Async version of trim()."""
        plan = self._plan(messages, system, tools)
        if plan is None:
            return Trimmed(list(messages))
        with self._record(plan) as responses:
            steps = self.summarize(plan.summary, plan.dropped)
            try:
                question = next(steps)
                while True:
                    responses.append(await self.llm.acomplete(question[1], system=question[0]))
                    question = steps.send(responses[-1])
            except StopIteration as stop:
                plan.summary = stop.value
        return Trimmed(plan.result(), responses)

    def _plan(
        self, messages: Sequence[Message], system: str | None, tools: Sequence[Tool]
    ) -> "_Plan | None":
        fixed = text_tokens(system or "") + sum(text_tokens(t.model_dump_json()) for t in tools)
        before = fixed + sum(message_tokens(m) for m in sent_messages(messages))
        if before <= self.max_tokens:
            return None
        found = last_cut(messages)
        first = found.start if found else 0
        summary = found.cut.summary if found else ""
        room = self.keep_tokens - fixed - max(self.summary_tokens, text_tokens(summary))
        start = _first_kept(messages, first, room)
        if start is None:
            self._warn(before)
            return None
        return _Plan(list(messages), first, start, summary, fixed, before)

    @contextmanager
    def _record(self, plan: "_Plan") -> Iterator[list[LLMResponse]]:
        responses: list[LLMResponse] = []
        span: Span
        with self.observability.start_span("context.trim", messages=len(plan.dropped)) as span:
            yield responses
            after = plan.fixed + sum(message_tokens(m) for m in sent_messages(plan.result()))
            span.set(tokens_before=plan.before, tokens_after=after)
        self.metrics.increment("context.trims")
        self.metrics.increment("context.trimmed_messages", len(plan.dropped))
        if after > self.max_tokens:
            self._warn(after)

    def _warn(self, size: int) -> None:
        self.observability.log_event(
            "context.too_large", level="WARNING", tokens=size, max_tokens=self.max_tokens
        )


@dataclass
class _Plan:
    messages: list[Message]
    first: int
    """The first message sent before this trim."""
    start: int
    """The first message sent after it."""
    summary: str
    fixed: int
    before: int

    @property
    def dropped(self) -> list[Message]:
        return self.messages[self.first : self.start]

    def result(self) -> list[Message]:
        cut = Cut(keep=len(self.messages) - self.start, summary=self.summary)
        return [*self.messages[:-1], self.messages[-1].model_copy(update={"cut": cut})]


def _first_kept(messages: Sequence[Message], first: int, room: int) -> int | None:
    """Where the kept messages should start, or None if nothing can go."""
    question = next((i for i in reversed(range(len(messages))) if messages[i].role == "user"), 0)
    best = shortest = None
    size = 0
    for i in reversed(range(first + 1, len(messages))):
        message = messages[i]
        size += message_tokens(without_thinking(message))
        # Within the last turn any round may come first, before it only a question.
        if message.role == "tool" or (i < question and message.role != "user"):
            continue
        shortest = i if shortest is None else shortest
        # The question is sent even if the messages after it are cut.
        if size + (message_tokens(messages[question]) if i > question else 0) > room:
            break
        best = i
    return shortest if best is None else best
