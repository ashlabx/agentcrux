"""run_tools() and its async and streaming versions. Shared tests run against all four."""

import asyncio
import json
import subprocess
import sys
import threading
import time
from contextlib import aclosing, closing
from datetime import date

import pytest
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from agentcrux import (
    ConfigError,
    LLMLayerConfig,
    Message,
    Pricing,
    ToolBlocked,
    ToolCall,
    ToolRoundLimitError,
    ToolsLayerConfig,
    UnknownProviderError,
    arun_tools,
    astream_tools,
    get_tool_provider,
    run_tools,
    stream_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider, Tool
from agentcrux.metrics import InMemoryMetricsProvider
from agentcrux.observability import StdlibObservabilityProvider
from agentcrux.observability.otel_provider import OtelObservabilityProvider
from agentcrux.tools import LocalToolProvider, MockToolProvider, ToolProvider, ToolResult


def _drain(*args, **kwargs):
    *_, last = stream_tools(*args, **kwargs)
    return last.run


async def _adrain(*args, **kwargs):
    return [event async for event in astream_tools(*args, **kwargs)][-1].run


RUNNERS = {
    "sync": run_tools,
    "async": lambda *args, **kwargs: asyncio.run(arun_tools(*args, **kwargs)),
    "stream": _drain,
    "async-stream": lambda *args, **kwargs: asyncio.run(_adrain(*args, **kwargs)),
}


@pytest.fixture(params=RUNNERS)
def run(request):
    return RUNNERS[request.param]


@pytest.fixture(params=["sync", "async"])
def collect(request):
    """Reads events, up to and including the first of type `until`."""

    def sync(*args, until=None, **kwargs):
        events = []
        with closing(stream_tools(*args, **kwargs)) as stream:
            for event in stream:
                events.append(event)
                if event.type == until:
                    break
        return events

    async def wait(*args, until=None, **kwargs):
        events = []
        async with aclosing(astream_tools(*args, **kwargs)) as stream:
            async for event in stream:
                events.append(event)
                if event.type == until:
                    break
        return events

    if request.param == "sync":
        return sync
    return lambda *args, **kwargs: asyncio.run(wait(*args, **kwargs))


def call(name, id="1", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments)


def script(*replies):
    return MockLLMProvider(replies=replies)


def results(outcome):
    return [(m.content, m.is_error) for m in outcome.messages if m.role == "tool"]


@pytest.fixture
def deleted():
    return []


@pytest.fixture
def delete(deleted):
    @tool(needs_approval=True)
    def delete(path: str):
        """Delete a file."""
        deleted.append(path)
        return "deleted"

    return delete


# --- the loop


def test_tools_run_until_there_is_an_answer(run):
    def double(n: int) -> int:
        """Double a number."""
        return n * 2

    async def shout(text: str) -> str:
        """Shout."""
        await asyncio.sleep(0)
        return text.upper()

    llm = script([call("double", n="4"), call("shout", id="2", text="hi")], "Done")
    outcome = run(llm, "Go", [double, tool(shout)])
    assert results(outcome) == [("8", False), ("HI", False)]
    assert (outcome.text, outcome.rounds) == ("Done", 2)
    assert [m.role for m in outcome.messages] == ["user", "assistant", "tool", "tool", "assistant"]
    assert [m.tool_call_id for m in outcome.messages[2:4]] == ["1", "2"]
    assert {t.name for t in llm.requests[0].tools} == {"double", "shout"}


def test_the_callers_messages_are_not_changed(run):
    messages = [Message.user("Go")]
    outcome = run(script(call("x"), "Done"), messages, MockToolProvider({"x": 1}))
    assert len(messages) == 1 and len(outcome.messages) == 4


def test_usage_and_cost_cover_every_round(run):
    config = LLMLayerConfig(provider="mock", pricing=Pricing(input=1, output=1))
    llm = MockLLMProvider(config, replies=[call("x"), "All done"])
    outcome = run(llm, "Go", MockToolProvider({"x": "a b"}))
    assert (outcome.usage.input_tokens, outcome.usage.output_tokens) == (1 + 3, 1 + 2)
    assert outcome.cost == pytest.approx(7 / 1_000_000)


def test_structured_output(run):
    class City(BaseModel):
        name: str

    llm = script(call("x"), {"name": "Oslo"})
    assert run(llm, "Go", MockToolProvider({"x": 1}), output_schema=City).output == City(
        name="Oslo"
    )


def test_the_round_limit_raises_without_running_the_last_tools(run):
    tools = MockToolProvider({"x": 1})
    with pytest.raises(ToolRoundLimitError) as error:
        run(script(*[call("x")] * 5), "Go", tools, max_rounds=3)
    assert len(tools.calls) == 2
    assert error.value.messages[-1].role == "tool"  # so the conversation can be continued


# --- things that go wrong


def test_the_model_hears_about_its_mistakes(run):
    def double(n: int):
        """Double."""

    llm = script(call("nope"), call("double", n="many"), "Sorry")
    first, second = results(run(llm, "Go", [double]))
    assert first == ("There is no tool named 'nope'.", True)
    assert second[1] and second[0].startswith("n: ")


def test_a_failing_tool_is_reported(run):
    def broken():
        """Break."""
        raise KeyError("oops")

    assert results(run(script(call("broken"), "Sorry"), "Go", [broken])) == [
        ("KeyError: 'oops'", True)
    ]


def test_a_broken_provider_is_reported(run):
    class Broken(ToolProvider):
        def list_tools(self):
            return [Tool(name="x", description="x", input_schema={"type": "object"})]

        def needs_approval(self, name):
            return False

        def call_tool(self, name, arguments):
            raise TimeoutError("server gone")

    outcome = run(script(call("x"), "Sorry"), "Go", Broken())
    assert results(outcome) == [("TimeoutError: server gone", True)]


@pytest.mark.parametrize("is_async", [False, True])
def test_a_stuck_tool_times_out(run, is_async):
    release = threading.Event()

    def stuck():
        """Hang."""
        release.wait(20)

    async def astuck():
        """Hang."""
        await asyncio.sleep(20)

    function = tool(name="stuck")(astuck if is_async else stuck)
    start = time.perf_counter()
    outcome = run(script(call("stuck"), "Sorry"), "Go", [function], timeout=0.2)
    assert time.perf_counter() - start < 5
    release.set()
    assert results(outcome) == [("Timed out after 0.2 seconds. It may still be running.", True)]


def test_a_stuck_tool_does_not_keep_the_program_alive():
    code = """
import asyncio, time
from agentcrux import *
from agentcrux.llm import MockLLMProvider
def stuck():
    "Hang."
    time.sleep(60)
def llm(): return MockLLMProvider(replies=[ToolCall(id="1", name="stuck", arguments={}), "ok"])
print(run_tools(llm(), "x", [stuck], timeout=0.1).text)
print(asyncio.run(arun_tools(llm(), "x", [stuck], timeout=0.1)).text)
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=30
    )
    assert result.stdout.split() == ["ok", "ok"], result.stderr


def test_any_result_can_be_sent(run):
    class Point(BaseModel):
        x: int

    circular = []
    circular.append(circular)
    values = {
        "a": {"day": date(2030, 1, 2)},
        "b": Point(x=1),
        "c": None,
        "d": object,
        "e": circular,
    }
    calls = [call(name, id=name) for name in values]
    texts = [text for text, _ in results(run(script(calls, "ok"), "Go", MockToolProvider(values)))]
    assert texts[:3] == ['{"day":"2030-01-02"}', '{"x":1}', "null"]
    assert len(texts) == 5


def test_long_results_are_shortened(run):
    outcome = run(
        script(call("x"), "ok"), "Go", MockToolProvider({"x": "a" * 500}), max_result_chars=10
    )
    assert results(outcome)[0][0] == "a" * 10 + "\n[Shortened: the first 10 of 500 characters.]"


# --- approval


def test_approval_is_required_up_front(run, delete, deleted):
    llm = script(call("delete", path="/x"))
    with pytest.raises(ConfigError, match="delete"):
        run(llm, "Go", [delete])
    assert llm.requests == [] and deleted == []


@pytest.mark.parametrize(
    ("answer", "allowed"), [(True, True), (False, False), (None, False), ("no", False)]
)
def test_only_true_approves(run, delete, deleted, answer, allowed):
    outcome = run(
        script(call("delete", path="/x"), "ok"), "Go", [delete], approve=lambda call: answer
    )
    assert deleted == (["/x"] if allowed else [])
    assert results(outcome) == [
        ("deleted", False) if allowed else ("The user declined this call.", True)
    ]


def test_other_providers_need_approval_by_default(run):
    class Remote(MockToolProvider):
        needs_approval = ToolProvider.needs_approval

    with pytest.raises(ConfigError, match="approve"):
        run(script("ok"), "Go", Remote({"x": 1}))


def test_a_safe_tool_is_not_asked_about(run):
    asked = []
    run(script(call("x"), "ok"), "Go", MockToolProvider({"x": 1}), approve=asked.append)
    assert asked == []


def test_async_approval_in_a_sync_run_never_approves(delete, deleted):
    async def approve(call):
        return True

    llm = script(call("delete", path="/x"))
    with pytest.raises(ConfigError, match="async"):
        run_tools(llm, "Go", [delete], approve=approve)
    assert deleted == []


# --- hooks


def test_hooks_and_approval_happen_in_order(run, delete, deleted):
    log = []

    def before(call):
        log.append(("before", call.arguments["path"]))
        return {"path": "/safe"}

    def approve(call):
        log.append(("approve", call.arguments["path"]))
        return True

    def after(call, result):
        log.append(("after", call.arguments["path"], result.output, list(deleted)))
        return result.model_copy(update={"output": "all gone"})

    outcome = run(
        script(call("delete", path="/x"), "ok"),
        "Go",
        [delete],
        before=before,
        approve=approve,
        after=after,
    )
    assert log == [
        ("before", "/x"),
        ("approve", "/safe"),
        ("after", "/safe", "deleted", ["/safe"]),
    ]
    assert results(outcome) == [("all gone", False)]


def test_before_may_change_arguments_in_place(run, delete, deleted):
    def before(call):
        call.arguments["path"] = "/safe"

    llm = script(call("delete", path="/x"), "ok")
    run(llm, "Go", [delete], before=before, approve=lambda call: True)
    assert deleted == ["/safe"]


def test_before_cannot_introduce_bad_arguments(run, delete, deleted):
    llm = script(call("delete", path="/x"), "ok")
    with pytest.raises(ConfigError, match="before"):
        run(llm, "Go", [delete], before=lambda call: {"wrong": 1}, approve=lambda call: True)
    assert deleted == []


def test_before_can_block(run, delete, deleted):
    after = []

    def before(call):
        raise ToolBlocked("not on Fridays")

    outcome = run(
        script(call("delete", path="/x"), "ok"),
        "Go",
        [delete],
        before=before,
        after=lambda *args: after.append(args),
        approve=lambda call: True,
    )
    assert results(outcome) == [("This call was blocked: not on Fridays", True)]
    assert deleted == [] and after == []


@pytest.mark.parametrize("broken", ["before", "approve"])
def test_a_broken_check_stops_every_tool_in_the_round(run, delete, deleted, broken):
    def check(call):
        if call.arguments["path"] == "/second":
            raise RuntimeError("bug")
        return {"path": "/first"} if broken == "before" else True

    hooks = {"approve": lambda call: True, broken: check}
    calls = [call("delete", path="/first"), call("delete", id="2", path="/second")]
    with pytest.raises(RuntimeError, match="bug"):
        run(script(calls, "ok"), "Go", [delete], **hooks)
    assert deleted == []


def test_after_sees_every_call_that_before_let_through(run, delete):
    seen = []

    def slow():
        """Wait."""
        time.sleep(1)

    def broken():
        """Break."""
        raise ValueError("x")

    calls = [call("delete", path="/x"), call("slow", id="2"), call("broken", id="3")]
    run(
        script(calls, "ok"),
        "Go",
        [delete, slow, broken],
        approve=lambda call: False,
        after=lambda call, result: seen.append(result.error),
        timeout=0.1,
    )
    assert seen == ["declined", "failed", "timeout"]  # each as soon as it has ended


def test_after_sees_the_whole_result(run):
    sizes = []
    run(
        script(call("x"), "ok"),
        "Go",
        MockToolProvider({"x": "a" * 500}),
        after=lambda call, result: sizes.append(len(result.output)),
        max_result_chars=10,
    )
    assert sizes == [500]


def test_hooks_may_be_async(delete, deleted):
    async def before(call):
        if call.arguments["path"] == "/no":
            raise ToolBlocked("no")
        return {"path": "/safe"}

    async def approve(call):
        return True

    async def after(call, result):
        return ToolResult(output="changed")

    calls = [call("delete", path="/no"), call("delete", id="2", path="/x")]
    outcome = asyncio.run(
        arun_tools(script(calls, "ok"), "Go", [delete], before=before, approve=approve, after=after)
    )
    assert deleted == ["/safe"]
    assert results(outcome) == [("This call was blocked: no", True), ("changed", False)]


# --- parallel calls


@pytest.mark.parametrize("parallel", [True, False])
def test_calls_in_a_round_run_together_if_allowed(run, parallel):
    lock, running, most = threading.Lock(), [0], [0]

    def work(n: int) -> int:
        """Work."""
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.3 - n * 0.1)
        with lock:
            running[0] -= 1
        return n

    calls = [call("work", id=str(n), n=n) for n in range(3)]
    outcome = run(script(calls, "ok"), "Go", [work], parallel=parallel)
    assert most[0] == (3 if parallel else 1)
    assert [text for text, _ in results(outcome)] == ["0", "1", "2"]


# --- telemetry


def test_spans_are_nested_even_across_threads(run):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    observability = OtelObservabilityProvider(tracer_provider=tracer_provider)

    def work(n: int):
        """Work."""
        with observability.start_span("inside", n=n):
            pass

    llm = MockLLMProvider(
        replies=[[call("work", n=1), call("work", id="2", n=2)], "ok"], observability=observability
    )
    run(llm, "Go", [work], observability=observability)
    spans = exporter.get_finished_spans()
    by_id = {span.context.span_id: span.name for span in spans}
    parents = sorted((s.name, by_id.get(s.parent.span_id) if s.parent else None) for s in spans)
    assert parents == [
        ("agent.run", None),
        ("inside", "tool.call"),
        ("inside", "tool.call"),
        ("llm.call", "agent.run"),
        ("llm.call", "agent.run"),
        ("tool.call", "agent.run"),
        ("tool.call", "agent.run"),
    ]


def test_a_rejected_call_is_logged_in_the_trace_of_its_run(run):
    spans, logs = InMemorySpanExporter(), InMemoryLogRecordExporter()
    tracer_provider, logger_provider = TracerProvider(), LoggerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(spans))
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(logs))
    observability = OtelObservabilityProvider(
        tracer_provider=tracer_provider, logger_provider=logger_provider
    )
    run(script(call("made_up"), "ok"), "Go", [], observability=observability)
    (log,) = logs.get_finished_logs()
    (span,) = spans.get_finished_spans()
    assert (log.log_record.span_id, span.name) == (span.context.span_id, "agent.run")


@pytest.mark.parametrize("record", [False, True])
def test_calls_are_recorded(run, caplog, record):
    metrics = InMemoryMetricsProvider()
    run(
        script([call("x", secretive="hush"), call("made_up", id="2")], "ok"),
        "Go",
        MockToolProvider({"x": "private result"}),
        observability=StdlibObservabilityProvider(),
        metrics=metrics,
        record_content=record,
    )
    counters = metrics.snapshot()["counters"]
    assert counters["tool.calls{status=ok,tool=x}"] == 1
    assert counters["tool.calls{status=unknown_tool,tool=unknown}"] == 1
    assert ("private result" in caplog.text) is record
    assert ("hush" in caplog.text) is record
    events = {json.loads(r.message)["event"] for r in caplog.records}
    assert {"agent.run.end", "tool.call.end", "tool.rejected"} <= events


# --- streaming


def test_events_arrive_in_order(collect, delete):
    def before(call):
        if call.arguments.get("path") == "/no":
            raise ToolBlocked("no")

    calls = [call("delete", id="1", path="/no"), call("delete", id="2", path="/x")]
    events = collect(
        script(calls, "All done"),
        "Go",
        [delete],
        before=before,
        approve=lambda call: True,
        after=lambda call, result: ToolResult(output="[hidden]"),
    )
    steps = [(e.type, e.call.id, e.result and e.result.output) for e in events if e.call]
    assert steps == [
        ("tool_start", "2", None),
        ("tool_end", "1", "This call was blocked: no"),
        ("tool_end", "2", "[hidden]"),
    ]
    assert "".join(e.text for e in events) == "All done"
    assert events[-1].type == "done" and events[-1].run.text == "All done"
    assert [e.type for e in events].count("done") == 1


def test_stopping_early_runs_no_more_tools(collect, caplog):
    tools = MockToolProvider({"x": 1})
    llm = script(call("x"), "Done")
    events = collect(
        llm, "Go", tools, until="tool_start", observability=StdlibObservabilityProvider()
    )
    assert [e.type for e in events] == ["tool_start"]
    assert tools.calls == [] and len(llm.requests) == 1
    ends = [json.loads(r.message) for r in caplog.records if "agent.run.end" in r.message]
    assert len(ends) == 1 and ends[0]["level"] == "INFO"


def test_nothing_runs_ahead_of_the_reader():
    tools = MockToolProvider({"x": 1})

    async def main():
        async with aclosing(astream_tools(script(call("x"), "Done"), "Go", tools)) as stream:
            assert (await anext(stream)).type == "tool_start"
            await asyncio.sleep(0.05)
            assert tools.calls == []
            assert (await anext(stream)).type == "tool_end"

    asyncio.run(main())


def test_a_stream_can_be_cancelled_while_a_tool_runs():
    state = []

    async def slow():
        """Wait."""
        try:
            await asyncio.sleep(20)
        except asyncio.CancelledError:
            state.append("cancelled")
            raise

    async def main():
        async with asyncio.timeout(0.2):
            async for _ in astream_tools(script(call("slow"), "Done"), "Go", [slow]):
                pass

    with pytest.raises(TimeoutError):
        asyncio.run(main())
    assert state == ["cancelled"]


def test_the_readers_own_spans_are_not_nested_in_the_run():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    observability = OtelObservabilityProvider(tracer_provider=tracer_provider)
    tools = MockToolProvider({"x": 1})
    for event in stream_tools(script(call("x"), "ok"), "Go", tools, observability=observability):
        with observability.start_span("reader", kind=event.type):
            pass
    readers = [s for s in exporter.get_finished_spans() if s.name == "reader"]
    assert len(readers) >= 4 and all(s.parent is None for s in readers)


# --- providers


def test_names_must_be_unique(run):
    def x():
        """X."""

    with pytest.raises(ConfigError, match="two tools"):
        run(script("ok"), "Go", [x, MockToolProvider({"x": 1})])
    with pytest.raises(ConfigError, match="two tools"):
        LocalToolProvider([x, x])


def test_factory():
    provider = get_tool_provider()
    provider.add(tool(description="Hi.")(lambda_like))
    assert [t.name for t in provider.list_tools()] == ["lambda_like"]
    assert isinstance(get_tool_provider(ToolsLayerConfig(provider="mock")), MockToolProvider)
    with pytest.raises(UnknownProviderError):
        get_tool_provider(ToolsLayerConfig(provider="nope"))


def lambda_like() -> None: ...


def test_calling_an_unknown_local_tool():
    assert LocalToolProvider().call_tool("x", {}).error == "unknown_tool"
