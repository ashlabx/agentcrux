import pytest

from agentcrux.config import MetricsLayerConfig
from agentcrux.errors import MissingDependencyError, UnknownProviderError
from agentcrux.metrics import factory
from agentcrux.metrics.factory import get_metrics_provider
from agentcrux.metrics.in_memory_provider import InMemoryMetricsProvider
from agentcrux.metrics.noop_provider import NoopMetricsProvider
from agentcrux.metrics.stdlib_provider import StdlibMetricsProvider


def test_noop_provider_resolves():
    provider = get_metrics_provider(MetricsLayerConfig(provider="noop"))
    assert isinstance(provider, NoopMetricsProvider)


def test_in_memory_provider_resolves():
    provider = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    assert isinstance(provider, InMemoryMetricsProvider)


def test_stdlib_provider_resolves():
    provider = get_metrics_provider(MetricsLayerConfig(provider="stdlib"))
    assert isinstance(provider, StdlibMetricsProvider)


def test_otel_provider_resolves():
    # Building it makes no network calls; exporting happens in the background.
    from agentcrux.metrics.otel_provider import OtelMetricsProvider

    provider = get_metrics_provider(MetricsLayerConfig(provider="otel"))
    assert isinstance(provider, OtelMetricsProvider)


def test_otel_provider_missing_dependency_raises(monkeypatch):
    # Act as if the `otel` extra isn't installed.
    monkeypatch.delitem(factory._REGISTRY, "otel")
    with pytest.raises(MissingDependencyError, match="otel"):
        get_metrics_provider(MetricsLayerConfig(provider="otel"))


def test_unknown_provider_raises():
    with pytest.raises(UnknownProviderError, match="noop"):
        get_metrics_provider(MetricsLayerConfig(provider="does-not-exist"))
