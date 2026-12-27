"""The parts of the LLM layer that don't depend on a vendor."""

import asyncio
import json
from enum import Enum

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from agentcrux import (
    ConfigError,
    LLMLayerConfig,
    LLMRequestError,
    LLMUnavailableError,
    Message,
    Pricing,
    ToolCall,
    UnknownProviderError,
    Usage,
    get_llm_provider,
)
from agentcrux.llm import (
    FallbackLLMProvider,
    HookedLLMProvider,
    LLMBackend,
    LLMResponse,
    MockLLMProvider,
)
from agentcrux.metrics import InMemoryMetricsProvider
from agentcrux.observability import StdlibObservabilityProvider
from agentcrux.observability.otel_provider import OtelObservabilityProvider

DOWN = LLMUnavailableError("down")


def _ask_all_ways(make):
    """Run the same question through all four methods, on a fresh provider each time."""

    async def astream():
        return [event async for event in make().astream("Hi")]

    return [
        make().complete("Hi"),
        asyncio.run(make().acomplete("Hi")),
        list(make().stream("Hi"))[-1].response,
        asyncio.run(astream())[-1].response,
    ]


def _otel():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OtelObservabilityProvider(tracer_provider=tracer_provider), exporter


# --- mock


def test_mock_echoes_and_streams():
    llm = MockLLMProvider()
    assert llm.complete("Hello").text == "You said: Hello"
    events = list(llm.stream("a b\nc"))
    assert "".join(e.text for e in events) == events[-1].response.text == "You said: a b\nc"


def test_mock_follows_a_script():
    call = ToolCall(id="1", name="search", arguments={})
    llm = MockLLMProvider(replies=[call, "Done", DOWN])
    assert llm.complete("Hi").tool_calls == [call]
    assert llm.complete("Hi").text == "Done"
    with pytest.raises(LLMUnavailableError):
        llm.complete("Hi")
    assert len(llm.requests) == 3


def test_mock_fills_in_a_schema():
    class Mood(Enum):
        HAPPY = "happy"

    class Part(BaseModel):
        size: int

    class Thing(BaseModel):
        name: str
        mood: Mood
        part: Part
        parts: list[Part]
        note: str | None = None

    assert isinstance(MockLLMProvider().complete("Hi", output_schema=Thing).output, Thing)


# --- telemetry


def test_every_call_is_recorded(caplog):
    metrics = InMemoryMetricsProvider()

    def make():
        config = LLMLayerConfig(provider="mock", pricing=Pricing(input=1, output=2))
        return MockLLMProvider(config, observability=StdlibObservabilityProvider(), metrics=metrics)

    responses = _ask_all_ways(make)
    ends = [json.loads(r.message) for r in caplog.records if ".end" in r.message]
    assert len(ends) == 4
    assert all(end["input_tokens"] == 1 and end["output_tokens"] == 3 for end in ends)
    assert "time_to_first_text_ms" in ends[2]
    assert "You said" not in caplog.text  # content is only recorded on request
    assert all(r.cost == pytest.approx(7 / 1_000_000) for r in responses)
    counters = metrics.snapshot()["counters"]
    assert counters["llm.calls{model=mock,provider=mock,status=ok}"] == 4
    assert counters["llm.output_tokens{model=mock,provider=mock}"] == 12


def test_content_is_recorded_on_request(caplog):
    config = LLMLayerConfig(provider="mock", record_content=True)
    get_llm_provider(config, observability=StdlibObservabilityProvider()).complete("Hello")
    end = json.loads(caplog.records[-1].message)
    assert end["prompt"][0]["content"] == "Hello" and end["reply"] == "You said: Hello"


def test_failures_are_recorded():
    metrics = InMemoryMetricsProvider()
    observability, spans = _otel()
    llm = MockLLMProvider(replies=[DOWN], observability=observability, metrics=metrics)
    with pytest.raises(LLMUnavailableError):
        llm.complete("Hi")
    assert metrics.counters["llm.calls{model=mock,provider=mock,status=error}"] == 1
    assert spans.get_finished_spans()[0].status.description == "down"


def test_cached_tokens_have_their_own_price():
    usage = Usage(input_tokens=100, output_tokens=10, cache_read_tokens=60, cache_write_tokens=20)
    pricing = Pricing(input=10, output=50, cache_read=1, cache_write=12)
    llm = MockLLMProvider(
        LLMLayerConfig(provider="mock", pricing=pricing),
        replies=[LLMResponse(text="x", stop_reason="stop", usage=usage)],
    )
    expected = 20 * 10 + 60 * 1 + 20 * 12 + 10 * 50
    assert llm.complete("Hi").cost == pytest.approx(expected / 1_000_000)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_stream_span_does_not_adopt_the_callers_spans(caplog, asynchronous):
    observability, exporter = _otel()
    llm = MockLLMProvider(observability=observability)

    async def read():
        async for _ in llm.astream("Hi"):
            with observability.start_span("mine"):
                pass

    with observability.start_span("outer"):
        if asynchronous:
            asyncio.run(read())
        else:
            for _ in llm.stream("Hi"):
                with observability.start_span("mine"):
                    pass

    spans = {span.name: span for span in exporter.get_finished_spans()}
    outer = spans["outer"].context.span_id
    assert spans["llm.call"].parent.span_id == outer
    assert spans["mine"].parent.span_id == outer
    assert "detach" not in caplog.text


@pytest.mark.parametrize("asynchronous", [False, True])
def test_leaving_a_stream_early_is_not_an_error(caplog, asynchronous):
    llm = MockLLMProvider(observability=StdlibObservabilityProvider())

    async def read():
        events = llm.astream("Hi")
        await anext(events)
        await events.aclose()

    if asynchronous:
        asyncio.run(read())
    else:
        events = llm.stream("Hi")
        next(events)
        events.close()
    assert [json.loads(r.message)["event"] for r in caplog.records] == [
        "llm.call.start",
        "llm.call.end",
    ]


# --- adding a vendor


def test_a_backend_needs_only_complete():
    class Custom(LLMBackend):
        name = "custom"

        def _complete(self, request):
            return LLMResponse(text="Hi", stop_reason="stop")

    responses = _ask_all_ways(lambda: Custom(LLMLayerConfig(provider="custom", model="m")))
    assert [(r.text, r.provider, r.model) for r in responses] == [("Hi", "custom", "m")] * 4


# --- fallback


def test_fallback_moves_on_when_unavailable(caplog):
    metrics = InMemoryMetricsProvider()

    def make():
        return FallbackLLMProvider(
            [MockLLMProvider(replies=[DOWN]), MockLLMProvider(replies=["Backup"])],
            observability=StdlibObservabilityProvider(),
            metrics=metrics,
        )

    assert [r.text for r in _ask_all_ways(make)] == ["Backup"] * 4
    assert metrics.counters["llm.fallbacks{failed=mock/mock,next=mock/mock}"] == 4
    assert json.loads(caplog.records[0].message)["error"] == "down"


def test_fallback_does_not_hide_mistakes():
    second = MockLLMProvider()
    llm = FallbackLLMProvider([MockLLMProvider(replies=[LLMRequestError("bad key")]), second])
    with pytest.raises(LLMRequestError, match="bad key"):
        llm.complete("Hi")
    assert second.requests == []


def test_fallback_reports_every_failure():
    def make():
        return FallbackLLMProvider(
            [MockLLMProvider(replies=[LLMUnavailableError(name)]) for name in ("one", "two")]
        )

    with pytest.raises(LLMUnavailableError, match="one; two"):
        make().complete("Hi")
    with pytest.raises(LLMUnavailableError, match="one; two"):
        list(make().stream("Hi"))


def test_fallback_never_switches_after_text_was_streamed():
    class Breaks(LLMBackend):
        name = "breaks"

        def _complete(self, request):
            raise DOWN

        def _stream(self, request):
            yield from list(MockLLMProvider().stream("Hi"))[:1]
            raise DOWN

    second = MockLLMProvider()
    llm = FallbackLLMProvider([Breaks(LLMLayerConfig(provider="breaks")), second])
    with pytest.raises(LLMUnavailableError):
        list(llm.stream("Hi"))
    assert second.requests == []


def test_fallback_from_config():
    mock = LLMLayerConfig(provider="mock")
    llm = get_llm_provider(LLMLayerConfig(provider="fallback", providers=[mock, mock]))
    assert llm.complete("Hi").provider == "mock"
    with pytest.raises(ConfigError):
        get_llm_provider(LLMLayerConfig(provider="fallback"))


# --- hooks


def test_hooks_can_change_the_request_and_see_the_result():
    seen = []

    def redact(request):
        return type(request)(messages=[Message.user("[hidden]")])

    def make():
        return HookedLLMProvider(
            MockLLMProvider(), before=redact, after=lambda *args: seen.append(args)
        )

    assert [r.text for r in _ask_all_ways(make)] == ["You said: [hidden]"] * 4
    assert [response.text for _, response, _ in seen] == ["You said: [hidden]"] * 4


def test_hooks_can_stop_a_call_and_see_errors():
    def refuse(request):
        raise PermissionError("no")

    inner = MockLLMProvider(replies=[DOWN])
    with pytest.raises(PermissionError):
        HookedLLMProvider(inner, before=refuse).complete("Hi")
    assert inner.requests == []

    errors = []
    llm = HookedLLMProvider(inner, after=lambda request, response, error: errors.append(error))
    with pytest.raises(LLMUnavailableError):
        llm.complete("Hi")
    assert errors == [DOWN]


def test_after_can_change_the_response():
    def hide(request, response, error):
        return response.model_copy(update={"text": "[hidden]"})

    def make():
        return HookedLLMProvider(MockLLMProvider(), after=hide)

    assert [r.text for r in _ask_all_ways(make)] == ["[hidden]"] * 4


def test_a_failing_after_hook_runs_only_once():
    calls = []

    def after(request, response, error):
        calls.append(error)
        raise RuntimeError("bug")

    llm = HookedLLMProvider(MockLLMProvider(), after=after)
    for ask in (lambda: llm.complete("Hi"), lambda: list(llm.stream("Hi"))):
        with pytest.raises(RuntimeError, match="bug"):
            ask()
    assert calls == [None, None]


def test_async_hooks_need_the_async_methods():
    async def before(request):
        return type(request)(messages=[Message.user("[hidden]")])

    async def after(request, response, error):
        return response.model_copy(update={"text": response.text + "!"})

    inner = MockLLMProvider()
    llm = HookedLLMProvider(inner, before=before, after=after)
    assert asyncio.run(llm.acomplete("Hi")).text == "You said: [hidden]!"
    with pytest.raises(ConfigError, match="async"):
        llm.complete("Hi")
    assert len(inner.requests) == 1


# --- requests and factory


def test_empty_messages_are_rejected():
    with pytest.raises(LLMRequestError):
        MockLLMProvider().complete([])


def test_unknown_provider():
    with pytest.raises(UnknownProviderError, match="anthropic"):
        get_llm_provider(LLMLayerConfig(provider="nope"))
