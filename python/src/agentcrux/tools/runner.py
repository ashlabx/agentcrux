"""Lets a model use tools until it has an answer.

Each call goes through these steps:
    1. check the arguments
    2. `before` may change the arguments, or raise ToolBlocked
    3. check the arguments again, if they changed
    4. `approve`, for tools that need it
    5. run the tool
    6. `after` may change the result
    7. shorten the result, and send it to the model

Steps 1-4 happen for every call in a round before any tool runs. They and step 6
handle one call at a time, so hooks needn't be thread-safe. The tools themselves
run at the same time, unless `parallel=False`.

Streaming adds events along the way but follows the same steps.

An exception from a hook other than ToolBlocked ends the run, so a broken safety
check never lets a call through. In an agent_tool(), it ends the main run too.
"""

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Generator, Iterator, Sequence
from concurrent.futures import wait
from contextlib import suppress
from contextvars import Context, ContextVar, copy_context
from dataclasses import dataclass
from typing import Any, Literal, TypedDict, Unpack

from pydantic import BaseModel
from pydantic_core import to_json

from .._hooks import asettle, settle
from .._telemetry import agent_name, agent_tag, in_own_context
from ..config import ContextLayerConfig
from ..context import ContextProvider, Trimmed, get_context_provider
from ..errors import (
    ConfigError,
    LLMRequestError,
    LLMUnavailableError,
    ToolBlocked,
    ToolRoundLimitError,
)
from ..llm import LLMProvider, LLMResponse, Message, Tool, ToolCall, Usage
from ..metrics import MetricsProvider, NoopMetricsProvider
from ..observability import NoopObservabilityProvider, ObservabilityProvider, Span
from ._threads import in_thread
from .base import InvalidArguments, ToolProvider, ToolResult
from .function_tool import FunctionTool
from .local_provider import LocalToolProvider

Tools = ToolProvider | Sequence[ToolProvider | FunctionTool | Callable[..., Any]]
BeforeTool = Callable[[ToolCall], dict[str, Any] | None | Awaitable[dict[str, Any] | None]]
AfterTool = Callable[[ToolCall, ToolResult], ToolResult | None | Awaitable[ToolResult | None]]
Approve = Callable[[ToolCall], bool | Awaitable[bool]]


@dataclass(frozen=True)
class ToolRun:
    """The outcome of run_tools()."""

    response: LLMResponse
    """The model's final reply."""
    messages: list[Message]
    """The whole conversation, ready to be continued."""
    rounds: int
    """How many times the model was called."""
    usage: Usage
    """Tokens used by all rounds together, and by any summaries and agent tools."""
    cost: float | None
    """Cost of the same calls, when the LLM config has `pricing`."""

    @property
    def text(self) -> str:
        return self.response.text

    @property
    def output(self) -> Any:
        """The parsed reply, when output_schema was given."""
        return self.response.output


@dataclass(frozen=True)
class ToolEvent:
    """Something that happened during stream_tools().

    text        the model wrote some more `text`
    tool_start  `call` was checked and approved, and is about to run
    tool_end    `call` has a `result`, as `after` left it. Calls that were
                rejected have this event only
    done        the model has answered, and `run` is what run_tools() returns
    """

    type: Literal["text", "tool_start", "tool_end", "done"]
    text: str = ""
    call: ToolCall | None = None
    result: ToolResult | None = None
    run: ToolRun | None = None


class ToolOptions(TypedDict, total=False):
    """The keyword arguments of run_tools(), which explains them."""

    system: str | None
    max_tokens: int | None
    stop: Sequence[str] | None
    output_schema: dict[str, Any] | type[BaseModel] | None
    approve: Approve | None
    before: BeforeTool | None
    after: AfterTool | None
    max_rounds: int
    timeout: float | None
    parallel: bool
    max_result_chars: int
    context: ContextProvider | ContextLayerConfig | None
    record_content: bool
    observability: ObservabilityProvider | None
    metrics: MetricsProvider | None


class EndRun(BaseException):
    """An error in an agent tool that must end the main run. It isn't an
    Exception, so that it isn't taken for a tool that failed."""

    def __init__(self, error: Exception) -> None:
        self.error = error


class _Stopped(Exception):
    """The caller stopped reading an async stream."""


@dataclass
class _Step:
    """One tool call on its way through a round."""

    call: ToolCall
    provider: ToolProvider | None = None
    result: ToolResult | None = None
    """Set early if the tool shouldn't run."""
    passed_before: bool = False
    fatal: Exception | None = None
    """An error that ends the run."""


def _split(tools: Tools) -> list[ToolProvider]:
    if isinstance(tools, ToolProvider):
        return [tools]
    providers = [item for item in tools if isinstance(item, ToolProvider)]
    functions = [item for item in tools if not isinstance(item, ToolProvider)]
    return [*providers, LocalToolProvider(functions)] if functions else providers


def _to_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    try:
        return to_json(output, fallback=str).decode()
    except ValueError:
        return str(output)


def _drive(steps: Generator[Any, Any, Any]) -> Any:
    """Run a generator that yields hook results, for a sync caller."""
    try:
        value = next(steps)
        while True:
            value = steps.send(settle(value))
    except StopIteration as stop:
        return stop.value


async def _adrive(steps: Generator[Any, Any, Any]) -> Any:
    """Run a generator that yields hook results, for an async caller."""
    try:
        value = next(steps)
        while True:
            try:
                settled = await asettle(value)
            except Exception as exc:
                value = steps.throw(exc)
            else:
                value = steps.send(settled)
    except StopIteration as stop:
        return stop.value


calling_run: ContextVar["Runner | None"] = ContextVar("calling_run", default=None)
"""The run whose tool is being run. Not set while hooks run."""


class Runner:
    def __init__(
        self,
        llm: LLMProvider,
        *,
        system: str | None = None,
        max_tokens: int | None = None,
        stop: Sequence[str] | None = None,
        output_schema: dict[str, Any] | type[BaseModel] | None = None,
        approve: Approve | None = None,
        before: BeforeTool | None = None,
        after: AfterTool | None = None,
        max_rounds: int = 10,
        timeout: float | None = 60,
        parallel: bool = True,
        max_result_chars: int = 50_000,
        context: ContextProvider | ContextLayerConfig | None = None,
        record_content: bool = False,
        observability: ObservabilityProvider | None = None,
        metrics: MetricsProvider | None = None,
        parent: "Runner | None" = None,
    ) -> None:
        if max_rounds < 1:
            raise ConfigError("max_rounds must be at least 1")
        self.llm = llm
        self.request = {
            "system": system,
            "max_tokens": max_tokens,
            "stop": stop,
            "output_schema": output_schema,
        }
        self.approve = approve
        self.before = before
        self.after = after
        self.max_rounds = max_rounds
        self.timeout = timeout
        self.parallel = parallel
        self.max_result_chars = max_result_chars
        self.record_content = record_content
        self.observability = observability or NoopObservabilityProvider()
        self.metrics = metrics or NoopMetricsProvider()
        if isinstance(context, ContextLayerConfig):
            context = get_context_provider(
                context, llm=llm, observability=observability, metrics=metrics
            )
        self.context = context
        self.tools: list[Tool] = []
        self.providers: dict[str, ToolProvider] = {}
        self.messages: list[Message] = []
        self.responses: list[LLMResponse] = []
        self.summaries: list[LLMResponse] = []
        self.helpers: list[LLMResponse] = []
        """Replies that agent tools got."""
        self.fatal = False
        """Whether the run ended with an error that must end the parent too."""
        # Agent tools share these, so that people aren't asked two things at once.
        self.lock = parent.lock if parent else threading.Lock()
        self.alock = parent.alock if parent else asyncio.Lock()

    def start(
        self,
        messages: str | Sequence[Message],
        offers: list[tuple[ToolProvider, list[Tool]]],
    ) -> None:
        self.messages = [Message.user(messages)] if isinstance(messages, str) else list(messages)
        if not self.messages:
            raise LLMRequestError("messages is empty")
        for provider, tools in offers:
            for tool in tools:
                if tool.name in self.providers:
                    raise ConfigError(f"two tools are named {tool.name!r}")
                self.providers[tool.name] = provider
                self.tools.append(tool)
        if self.approve is None:
            names = [name for name, owner in self.providers.items() if owner.needs_approval(name)]
            if names:
                raise ConfigError(
                    f"these tools need approval, so pass `approve`: {', '.join(names)}"
                )

    def trimmed(self, trimmed: Trimmed) -> None:
        self.messages = trimmed.messages
        self.summaries += trimmed.responses

    def take(self, response: LLMResponse) -> bool:
        """Add a reply to the conversation. True if it asks for tools."""
        self.responses.append(response)
        if response.stop_reason != "tool_use":
            self.messages.append(response.to_message())
            return False
        if len(self.responses) == self.max_rounds:
            raise ToolRoundLimitError(self.max_rounds, self.messages)
        self.messages.append(response.to_message())
        return True

    def replies(self) -> list[LLMResponse]:
        """Everything that was paid for."""
        return [*self.responses, *self.summaries, *self.helpers]

    def outcome(self, span: Span) -> ToolRun:
        calls = self.replies()
        usage = Usage(
            **{
                name: sum(getattr(response.usage, name) for response in calls)
                for name in Usage.model_fields
            }
        )
        costs = [response.cost for response in calls if response.cost is not None]
        span.set(rounds=len(self.responses), stop_reason=self.responses[-1].stop_reason)
        return ToolRun(
            response=self.responses[-1],
            messages=self.messages,
            rounds=len(self.responses),
            usage=usage,
            cost=sum(costs) if costs else None,
        )

    def run_hooks(self, context: Context, steps: Generator[Any, Any, Any]) -> Any:
        """Run prepare() or finish()."""
        with self.lock:
            try:
                return context.run(_drive, steps)
            except Exception:
                self.fatal = True
                raise

    async def arun_hooks(self, steps: Generator[Any, Any, Any]) -> Any:
        async with self.alock:
            try:
                return await _adrive(steps)
            except Exception:
                self.fatal = True
                raise

    def prepare(self, call: ToolCall) -> Generator[Any, Any, _Step]:
        """Steps 1-4. Yields what hooks return, to be awaited if need be."""
        provider = self.providers.get(call.name)
        if provider is None:
            message = f"There is no tool named {call.name!r}."
            return _Step(call, result=ToolResult(output=message, error="unknown_tool"))
        try:
            arguments = provider.check_arguments(call.name, call.arguments)
        except InvalidArguments as exc:
            return _Step(call, result=ToolResult(output=str(exc), error="invalid_arguments"))
        call = call.model_copy(update={"arguments": arguments, "agent": agent_name.get()})

        if self.before:
            seen = call.model_copy(deep=True)
            try:
                returned = yield self.before(seen)
            except ToolBlocked as exc:
                message = f"This call was blocked: {exc}"
                return _Step(call, result=ToolResult(output=message, error="blocked"))
            changed = seen.arguments if returned is None else returned
            if changed != arguments:
                try:
                    arguments = provider.check_arguments(call.name, changed)
                except InvalidArguments as exc:
                    raise ConfigError(
                        f"`before` gave tool {call.name!r} invalid arguments: {exc}"
                    ) from exc
                call = call.model_copy(update={"arguments": arguments})

        step = _Step(call, provider, passed_before=True)
        if provider.needs_approval(call.name):
            approved = yield self.approve(call.model_copy(deep=True))
            if approved is not True:
                message = "The user declined this call."
                step.result = ToolResult(output=message, error="declined")
        return step

    def finish(self, step: _Step) -> Generator[Any, Any, ToolEvent]:
        """Steps 6 and 7."""
        result = step.result
        if self.after and step.passed_before:
            result = (yield self.after(step.call, result)) or result
        text = _to_text(result.output)
        if len(text) > self.max_result_chars:
            text = (
                f"{text[: self.max_result_chars]}\n"
                f"[Shortened: the first {self.max_result_chars} of {len(text)} characters.]"
            )
        self.messages.append(Message.tool(step.call, text, is_error=result.error is not None))
        return ToolEvent("tool_end", call=step.call, result=result)

    def count(self, step: _Step) -> None:
        # A made-up name mustn't create a new metric series.
        name = step.call.name if step.call.name in self.providers else "unknown"
        self.metrics.increment(
            "tool.calls", tool=name, status=step.result.error or "ok", **agent_tag()
        )

    def reject(self, step: _Step) -> None:
        """Record a call that never ran."""
        self.count(step)
        self.observability.log_event(
            "tool.rejected",
            level="WARNING",
            tool=step.call.name,
            reason=step.result.error,
            **agent_tag(),
        )

    def span(self, step: _Step) -> Any:
        return in_own_context(
            self.observability.start_span("tool.call", tool=step.call.name, **agent_tag())
        )

    def record(self, step: _Step, result: ToolResult | None, start: float, span: Span) -> None:
        if result is None:
            message = f"Timed out after {self.timeout:g} seconds. It may still be running."
            result = ToolResult(output=message, error="timeout")
        elapsed = round((time.perf_counter() - start) * 1000, 2)
        step.result = result.model_copy(update={"duration_ms": elapsed})
        span.set(status=result.error or "ok")
        if self.record_content:
            span.set(arguments=step.call.arguments, result=_to_text(result.output))
        self.count(step)
        self.metrics.observe("tool.duration_ms", elapsed, tool=step.call.name, **agent_tag())

    def limit(self, step: _Step) -> float | None:
        return self.timeout if step.provider.has_time_limit(step.call.name) else None

    def ended(self, step: _Step, end: EndRun) -> ToolResult:
        step.fatal = end.error
        return ToolResult(output=f"{type(end.error).__name__}: {end.error}", error="failed")

    def raise_fatal(self, steps: list[_Step]) -> None:
        for step in steps:
            if step.fatal:
                self.fatal = True
                raise step.fatal

    def execute(self, step: _Step) -> None:
        """Step 5."""

        def work() -> ToolResult:
            try:
                return step.provider.call_tool(step.call.name, step.call.arguments)
            except Exception as exc:
                return ToolResult(output=f"{type(exc).__name__}: {exc}", error="failed")

        start = time.perf_counter()
        with self.span(step) as (context, span):
            context.run(calling_run.set, self)
            running = context.run(in_thread, work)
            try:
                result = running.result(self.limit(step))
            except TimeoutError:
                result = None
            except EndRun as end:
                result = self.ended(step, end)
            self.record(step, result, start, span)

    async def aexecute(self, step: _Step) -> None:
        async def work() -> ToolResult:
            try:
                return await step.provider.acall_tool(step.call.name, step.call.arguments)
            except Exception as exc:
                return ToolResult(output=f"{type(exc).__name__}: {exc}", error="failed")

        start = time.perf_counter()
        with self.span(step) as (context, span):
            context.run(calling_run.set, self)
            running = asyncio.create_task(work(), context=context.run(copy_context))
            try:
                # Unlike wait_for(), this doesn't wait for a tool that ignores being cancelled.
                done, _ = await asyncio.wait({running}, timeout=self.limit(step))
            finally:
                running.cancel()
            try:
                result = running.result() if done else None
            except EndRun as end:
                result = self.ended(step, end)
            self.record(step, result, start, span)

    def ready(self, steps: list[_Step]) -> list[_Step]:
        """The calls to run. The others are recorded as rejected."""
        for step in steps:
            if step.result is not None:
                self.reject(step)
        return [step for step in steps if step.result is None]

    def execute_all(self, steps: list[_Step]) -> None:
        if self.parallel and len(steps) > 1:
            running = [in_thread(self.execute, step) for step in steps]
            wait(running)
            for future in running:
                future.result()
        else:
            for step in steps:
                self.execute(step)
                self.raise_fatal([step])
        self.raise_fatal(steps)

    async def aexecute_all(self, steps: list[_Step]) -> None:
        if self.parallel:
            await asyncio.gather(*(self.aexecute(step) for step in steps))
        else:
            for step in steps:
                await self.aexecute(step)
                self.raise_fatal([step])
        self.raise_fatal(steps)

    def agent_span(self) -> Any:
        return self.observability.start_span("agent.run", tool_count=len(self.tools), **agent_tag())

    def events(
        self, messages: str | Sequence[Message], tools: Tools, *, streaming: bool
    ) -> Iterator[ToolEvent]:
        self.start(messages, [(p, p.list_tools()) for p in _split(tools)])
        with in_own_context(self.agent_span()) as (context, span):
            while True:
                request = {"tools": self.tools, **self.request}
                if self.context:
                    sizes = {"system": self.request["system"], "tools": self.tools}
                    self.trimmed(context.run(self.context.trim, self.messages, **sizes))
                if streaming:
                    response = yield from self.stream_reply(context, request)
                else:
                    response = context.run(self.llm.complete, self.messages, **request)
                if not self.take(response):
                    yield ToolEvent("done", run=self.outcome(span))
                    return
                steps = [
                    self.run_hooks(context, self.prepare(call)) for call in response.tool_calls
                ]
                ready = self.ready(steps)
                for step in ready:
                    yield ToolEvent("tool_start", call=step.call)
                context.run(self.execute_all, ready)
                for step in steps:
                    yield self.run_hooks(context, self.finish(step))

    def stream_reply(
        self, context: Context, request: dict[str, Any]
    ) -> Generator[ToolEvent, None, LLMResponse]:
        response = None
        pieces = self.llm.stream(self.messages, **request)
        try:
            while (piece := context.run(next, pieces, None)) is not None:
                response = piece.response or response
                if piece.text:
                    yield ToolEvent("text", text=piece.text)
        finally:
            pieces.close()
        return self.complete_reply(response)

    def complete_reply(self, response: LLMResponse | None) -> LLMResponse:
        if response is None:
            raise LLMUnavailableError("the stream ended before the reply was complete")
        return response

    async def arun(
        self,
        messages: str | Sequence[Message],
        tools: Tools,
        emit: Callable[[ToolEvent], Awaitable[None]] | None = None,
    ) -> ToolRun | None:
        """The async loop. Streams if given `emit`, which may raise _Stopped."""
        self.start(messages, [(p, await p.alist_tools()) for p in _split(tools)])
        with self.agent_span() as span, suppress(_Stopped):
            while True:
                request = {"tools": self.tools, **self.request}
                if self.context:
                    sizes = {"system": self.request["system"], "tools": self.tools}
                    self.trimmed(await self.context.atrim(self.messages, **sizes))
                if emit:
                    response = await self.astream_reply(request, emit)
                else:
                    response = await self.llm.acomplete(self.messages, **request)
                if not self.take(response):
                    run = self.outcome(span)
                    if emit:
                        await emit(ToolEvent("done", run=run))
                    return run
                steps = [await self.arun_hooks(self.prepare(call)) for call in response.tool_calls]
                ready = self.ready(steps)
                for step in ready if emit else ():
                    await emit(ToolEvent("tool_start", call=step.call))
                await self.aexecute_all(ready)
                for step in steps:
                    event = await self.arun_hooks(self.finish(step))
                    if emit:
                        await emit(event)
        return None

    async def astream_reply(
        self, request: dict[str, Any], emit: Callable[[ToolEvent], Awaitable[None]]
    ) -> LLMResponse:
        response = None
        pieces = self.llm.astream(self.messages, **request)
        try:
            async for piece in pieces:
                response = piece.response or response
                if piece.text:
                    await emit(ToolEvent("text", text=piece.text))
        finally:
            await pieces.aclose()
        return self.complete_reply(response)


def run_tools(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    *,
    system: str | None = None,
    max_tokens: int | None = None,
    stop: Sequence[str] | None = None,
    output_schema: dict[str, Any] | type[BaseModel] | None = None,
    approve: Approve | None = None,
    before: BeforeTool | None = None,
    after: AfterTool | None = None,
    max_rounds: int = 10,
    timeout: float | None = 60,
    parallel: bool = True,
    max_result_chars: int = 50_000,
    context: ContextProvider | ContextLayerConfig | None = None,
    record_content: bool = False,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> ToolRun:
    """Ask a model something, and run the tools it asks for until it answers.

    tools             functions, or tool providers, or a mix
    approve           approve(call) returns True to allow a tool that needs approval
    before            before(call) may return new arguments, or raise ToolBlocked
    after             after(call, result) may return a new result. It runs for
                      every call that `before` let through, even if it was
                      declined, failed or timed out
    max_rounds        how often the model may be called; ToolRoundLimitError after that
    timeout           seconds each tool may take. A function that overruns is
                      abandoned, but Python can't stop it, so it may still finish.
                      Tools made by agent_tool() have limits of their own
    max_result_chars  longer results are shortened
    context           what to do when the conversation gets too long; by default
                      it is always sent whole
    record_content    also record arguments and results in telemetry

    The remaining arguments are the same as for llm.complete().
    """
    runner = Runner(
        llm,
        system=system,
        max_tokens=max_tokens,
        stop=stop,
        output_schema=output_schema,
        approve=approve,
        before=before,
        after=after,
        max_rounds=max_rounds,
        timeout=timeout,
        parallel=parallel,
        max_result_chars=max_result_chars,
        context=context,
        record_content=record_content,
        observability=observability,
        metrics=metrics,
    )
    *_, last = runner.events(messages, tools, streaming=False)
    return last.run


async def arun_tools(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    **options: Unpack[ToolOptions],
) -> ToolRun:
    """Async version of run_tools(). `approve`, `before` and `after` may be async."""
    return await Runner(llm, **options).arun(messages, tools)


def stream_tools(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    **options: Unpack[ToolOptions],
) -> Iterator[ToolEvent]:
    """Like run_tools(), but yields a ToolEvent for each thing that happens.

    Nothing happens between events: the next step starts when you ask for the
    next event. If you stop reading, no further tools are run.
    """
    return Runner(llm, **options).events(messages, tools, streaming=True)


async def astream_tools(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    **options: Unpack[ToolOptions],
) -> AsyncIterator[ToolEvent]:
    """Async version of stream_tools(). `approve`, `before` and `after` may be async."""
    runner = Runner(llm, **options)
    events: asyncio.Queue[ToolEvent | None] = asyncio.Queue()
    stopped = False

    async def emit(event: ToolEvent) -> None:
        events.put_nowait(event)
        await events.join()  # until the caller asks for the next one
        if stopped:
            raise _Stopped

    async def work() -> None:
        try:
            await runner.arun(messages, tools, emit)
        finally:
            events.put_nowait(None)

    # The loop has a task of its own, as its spans and an SDK's streams must be
    # closed in the task that opened them. A generator can't promise that.
    task = asyncio.create_task(work())
    try:
        while (event := await events.get()) is not None:
            yield event
            events.task_done()
        await task
    except GeneratorExit:
        stopped = True
        events.task_done()
        await asyncio.wait({task})
        raise
    finally:
        task.cancel()
