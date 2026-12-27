"""OtelObservabilityProvider, using in-memory exporters instead of the network."""

from unittest.mock import patch

import pytest
from opentelemetry.sdk.logs import LoggerProvider
from opentelemetry.sdk.logs.export import InMemoryLogRecordExporter, SimpleLogRecordProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from agentcrux.config import ObservabilityLayerConfig
from agentcrux.errors import ConfigError, UnsafeTelemetryKeyError
from agentcrux.observability.otel_provider import OtelObservabilityProvider


def _provider(level: str = "INFO"):
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    log_exporter = InMemoryLogRecordExporter()
    logger_provider = LoggerProvider()
    logger_provider.add_log_record_processor(SimpleLogRecordProcessor(log_exporter))

    provider = OtelObservabilityProvider(
        ObservabilityLayerConfig(provider="otel", level=level),
        tracer_provider=tracer_provider,
        logger_provider=logger_provider,
    )
    return provider, span_exporter, log_exporter


def test_start_span_records_a_real_span_with_attributes():
    provider, span_exporter, _ = _provider()

    with provider.start_span("agent.step", step=1):
        pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].name == "agent.step"
    assert spans[0].attributes["step"] == 1
    assert spans[0].status.status_code == StatusCode.UNSET


def test_log_event_rejects_credential_shaped_fields():
    provider, _, _ = _provider()
    with pytest.raises(UnsafeTelemetryKeyError):
        provider.log_event("llm.call", api_key="sk-live-secret")


def test_start_span_rejects_credential_shaped_attrs():
    provider, _, _ = _provider()
    with pytest.raises(UnsafeTelemetryKeyError):
        with provider.start_span("llm.call", client_secret="raw-value"):
            pass


def test_log_event_allows_token_count_field():
    provider, _, log_exporter = _provider()
    provider.log_event("llm.call", tokens=12)
    assert len(log_exporter.get_finished_logs()) == 1


def test_start_span_records_exception_and_error_status_then_reraises():
    provider, span_exporter, _ = _provider()

    try:
        with provider.start_span("tool.call"):
            raise ValueError("boom")
    except ValueError:
        pass

    spans = span_exporter.get_finished_spans()
    assert len(spans) == 1
    assert spans[0].status.status_code == StatusCode.ERROR
    assert any(event.name == "exception" for event in spans[0].events)


def test_log_event_emits_a_log_record():
    provider, _, log_exporter = _provider()

    provider.log_event("tool.result", step=1, ok=True)

    records = log_exporter.get_finished_logs()
    assert len(records) == 1
    assert records[0].log_record.body == "tool.result"
    assert dict(records[0].log_record.attributes) == {"step": 1, "ok": True}


def test_log_event_level_sets_severity_number():
    from opentelemetry.logs import SeverityNumber

    provider, _, log_exporter = _provider()

    provider.log_event("step.failed", level="error")

    record = log_exporter.get_finished_logs()[0].log_record
    assert record.severity_number == SeverityNumber.ERROR


def test_level_threshold_drops_events_below_it():
    provider, _, log_exporter = _provider(level="WARNING")

    provider.log_event("step.finished")  # INFO by default
    provider.log_event("step.failed", level="error")

    records = log_exporter.get_finished_logs()
    assert len(records) == 1
    assert records[0].log_record.body == "step.failed"


def test_log_event_inside_span_is_correlated_by_trace_id():
    provider, span_exporter, log_exporter = _provider()

    with provider.start_span("agent.step"):
        provider.log_event("step.finished")

    span = span_exporter.get_finished_spans()[0]
    record = log_exporter.get_finished_logs()[0].log_record
    assert record.trace_id == span.context.trace_id
    assert record.span_id == span.context.span_id


def test_endpoint_and_headers_are_passed_to_the_real_exporters():
    # Builds the real exporters' arguments, with the exporters themselves mocked.
    with (
        patch("agentcrux.observability.otel_provider.OTLPSpanExporter") as span_exporter_cls,
        patch("agentcrux.observability.otel_provider.OTLPLogExporter") as log_exporter_cls,
    ):
        OtelObservabilityProvider(
            ObservabilityLayerConfig(
                provider="otel",
                extra={
                    "traces_endpoint": "https://otlp.example.com/v1/traces",
                    "logs_endpoint": "https://otlp.example.com/v1/logs",
                    "headers": {"api-key": "secret"},
                },
            )
        )

    span_exporter_cls.assert_called_once_with(
        endpoint="https://otlp.example.com/v1/traces", headers={"api-key": "secret"}
    )
    log_exporter_cls.assert_called_once_with(
        endpoint="https://otlp.example.com/v1/logs", headers={"api-key": "secret"}
    )


def test_headers_env_resolves_from_environment_and_merges_with_headers(monkeypatch):
    monkeypatch.setenv("OTLP_API_KEY", "key-from-env")

    with patch("agentcrux.observability.otel_provider.OTLPSpanExporter") as span_exporter_cls:
        OtelObservabilityProvider(
            ObservabilityLayerConfig(
                provider="otel",
                extra={
                    "traces_endpoint": "https://otlp.example.com/v1/traces",
                    "headers": {"x-dataset": "agentcrux"},
                    "headers_env": {"x-api-key": "OTLP_API_KEY"},
                },
            )
        )

    span_exporter_cls.assert_called_once_with(
        endpoint="https://otlp.example.com/v1/traces",
        headers={"x-dataset": "agentcrux", "x-api-key": "key-from-env"},
    )


def test_headers_env_raises_clearly_when_the_env_var_is_unset(monkeypatch):
    monkeypatch.delenv("MISSING_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="MISSING_API_KEY"):
        OtelObservabilityProvider(
            ObservabilityLayerConfig(
                provider="otel",
                extra={"headers_env": {"api-key": "MISSING_API_KEY"}},
            )
        )
