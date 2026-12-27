"""Edge cases shared by, or common to, the observability and metrics layers."""

import asyncio
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError

from agentcrux import MetricsLayerConfig, ObservabilityLayerConfig
from agentcrux.metrics import InMemoryMetricsProvider
from agentcrux.observability import StdlibObservabilityProvider
from agentcrux.observability.otel_provider import OtelObservabilityProvider


def _records(caplog):
    return [json.loads(r.message) for r in caplog.records]


def _otel():
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OtelObservabilityProvider(tracer_provider=tracer_provider), exporter


def test_span_attrs_may_share_names_with_builtin_fields(caplog):
    attrs = {"name": "search", "level": 3, "error": "x", "duration_ms": -1, "event": "y"}
    with StdlibObservabilityProvider().start_span("tool.call", **attrs):
        pass
    start, end = _records(caplog)
    assert start["name"] == "search"
    assert (start["event"], end["event"]) == ("tool.call.start", "tool.call.end")
    assert end["duration_ms"] >= 0


async def _cancelled_inside_span(provider):
    async def work():
        with provider.start_span("llm.call"):
            await asyncio.sleep(60)

    task = asyncio.create_task(work())
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_stdlib_records_a_cancelled_span(caplog):
    asyncio.run(_cancelled_inside_span(StdlibObservabilityProvider()))
    events = [r for r in _records(caplog) if r["event"].startswith("llm.call")]
    assert [r["event"] for r in events] == ["llm.call.start", "llm.call.error"]
    assert events[1]["error_type"] == "CancelledError"


def test_otel_records_a_cancelled_span_as_an_error():
    provider, exporter = _otel()
    asyncio.run(_cancelled_inside_span(provider))
    assert exporter.get_finished_spans()[0].status.description == "CancelledError"


def test_otel_records_an_exception_once():
    provider, exporter = _otel()
    with pytest.raises(ValueError):
        with provider.start_span("llm.call"):
            raise ValueError("boom")
    assert len(exporter.get_finished_spans()[0].events) == 1


def test_otel_keeps_attributes_that_are_not_simple_types():
    provider, exporter = _otel()
    with provider.start_span("tool.call", args={"q": "cats"}):
        pass
    assert exporter.get_finished_spans()[0].attributes["args"] == '{"q": "cats"}'


@pytest.mark.parametrize("config", [ObservabilityLayerConfig, MetricsLayerConfig])
def test_config_rejects_unknown_levels_and_fields(config):
    with pytest.raises(ValidationError, match="unknown level"):
        config(level="LOUD")
    with pytest.raises(ValidationError):
        config(providr="stdlib")
    assert config(level="debug").level == "DEBUG"


def test_in_memory_counters_do_not_lose_updates_across_threads():
    metrics = InMemoryMetricsProvider()
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: [metrics.increment("n") for _ in range(2000)], range(8)))
    assert metrics.counters["n"] == 16000


@pytest.mark.parametrize(
    "setup", ["", "import logging; logging.basicConfig(format='%(message)s'); "]
)
def test_each_event_is_printed_once(setup):
    code = setup + (
        "from agentcrux.observability import StdlibObservabilityProvider as P; P().log_event('hi')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert [json.loads(line)["event"] for line in result.stderr.splitlines()] == ["hi"]


def test_base_package_works_without_opentelemetry():
    code = (
        "import sys; sys.modules['opentelemetry'] = None\n"
        "import agentcrux as a\n"
        "a.get_metrics_provider().increment('n')\n"
        "try: a.get_observability_provider(a.ObservabilityLayerConfig(provider='otel'))\n"
        "except a.MissingDependencyError as e: print(e)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert "agentcrux[otel]" in result.stdout
