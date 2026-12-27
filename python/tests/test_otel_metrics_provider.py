"""OtelMetricsProvider, read through an in-memory reader instead of the network."""

from unittest.mock import patch

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from agentcrux.config import MetricsLayerConfig
from agentcrux.errors import ConfigError, UnsafeTelemetryKeyError
from agentcrux.metrics.otel_provider import OtelMetricsProvider


def _provider(level: str = "INFO"):
    reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[reader])
    provider = OtelMetricsProvider(
        MetricsLayerConfig(provider="otel", level=level), meter_provider=meter_provider
    )
    return provider, reader


def _collect_points(reader):
    """{metric_name: [data_point, ...]} for everything recorded so far."""
    points = {}
    for resource_metrics in reader.get_metrics_data().resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                points[metric.name] = list(metric.data.data_points)
    return points


def test_increment_creates_a_counter_and_accumulates():
    provider, reader = _provider()

    provider.increment("tool.calls")
    provider.increment("tool.calls")

    data_points = _collect_points(reader)["tool.calls"]
    assert len(data_points) == 1
    assert data_points[0].value == 2


def test_increment_with_tags_are_recorded_as_attributes():
    provider, reader = _provider()

    provider.increment("tool.results", ok=True)

    data_points = _collect_points(reader)["tool.results"]
    assert data_points[0].attributes == {"ok": True}


def test_increment_rejects_credential_shaped_tags():
    provider, _ = _provider()
    with pytest.raises(UnsafeTelemetryKeyError):
        provider.increment("llm.call", api_key="sk-live-secret")


def test_observe_allows_token_count_tag():
    provider, reader = _provider()
    provider.observe("llm.tokens", 128, tokens=128)
    assert len(_collect_points(reader)["llm.tokens"]) == 1


def test_gauge_creates_a_gauge_and_overwrites():
    provider, reader = _provider()

    provider.gauge("queue.depth", 1)
    provider.gauge("queue.depth", 3)

    data_points = _collect_points(reader)["queue.depth"]
    assert data_points[0].value == 3


def test_observe_creates_a_histogram_and_records_each_sample():
    provider, reader = _provider()

    provider.observe("llm.output_tokens", 10)
    provider.observe("llm.output_tokens", 20)

    data_points = _collect_points(reader)["llm.output_tokens"]
    assert data_points[0].count == 2
    assert data_points[0].sum == 30


def test_same_metric_name_reuses_the_cached_instrument():
    provider, _ = _provider()

    provider.increment("tool.calls")
    first = provider._instruments["counter", "tool.calls"]
    provider.increment("tool.calls")
    second = provider._instruments["counter", "tool.calls"]

    assert first is second


def test_level_threshold_drops_calls_below_it():
    provider, reader = _provider(level="WARNING")

    provider.increment("tool.calls")  # INFO by default, dropped
    provider.increment("tool.errors", level="error")  # kept

    data_points = _collect_points(reader)
    assert "tool.calls" not in data_points
    assert data_points["tool.errors"][0].value == 1


def test_endpoint_and_headers_are_passed_to_the_real_exporter():
    # Builds the real exporters' arguments, with the exporters themselves mocked.
    with patch("agentcrux.metrics.otel_provider.OTLPMetricExporter") as exporter_cls:
        OtelMetricsProvider(
            MetricsLayerConfig(
                provider="otel",
                extra={
                    "endpoint": "https://otlp.example.com/v1/metrics",
                    "headers": {"api-key": "secret"},
                },
            )
        )

    exporter_cls.assert_called_once_with(
        endpoint="https://otlp.example.com/v1/metrics", headers={"api-key": "secret"}
    )


def test_headers_env_resolves_from_environment_and_merges_with_headers(monkeypatch):
    monkeypatch.setenv("OTLP_API_KEY", "key-from-env")

    with patch("agentcrux.metrics.otel_provider.OTLPMetricExporter") as exporter_cls:
        OtelMetricsProvider(
            MetricsLayerConfig(
                provider="otel",
                extra={
                    "endpoint": "https://otlp.example.com/v1/metrics",
                    "headers": {"x-dataset": "agentcrux"},
                    "headers_env": {"x-api-key": "OTLP_API_KEY"},
                },
            )
        )

    exporter_cls.assert_called_once_with(
        endpoint="https://otlp.example.com/v1/metrics",
        headers={"x-dataset": "agentcrux", "x-api-key": "key-from-env"},
    )


def test_headers_env_raises_clearly_when_the_env_var_is_unset(monkeypatch):
    monkeypatch.delenv("MISSING_API_KEY", raising=False)

    with pytest.raises(ConfigError, match="MISSING_API_KEY"):
        OtelMetricsProvider(
            MetricsLayerConfig(
                provider="otel",
                extra={"headers_env": {"api-key": "MISSING_API_KEY"}},
            )
        )
