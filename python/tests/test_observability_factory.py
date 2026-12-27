import pytest

from agentcrux.config import ObservabilityLayerConfig
from agentcrux.errors import MissingDependencyError, UnknownProviderError
from agentcrux.observability import factory
from agentcrux.observability.factory import get_observability_provider
from agentcrux.observability.noop_provider import NoopObservabilityProvider
from agentcrux.observability.stdlib_provider import StdlibObservabilityProvider


def test_noop_provider_resolves():
    provider = get_observability_provider(ObservabilityLayerConfig(provider="noop"))
    assert isinstance(provider, NoopObservabilityProvider)


def test_stdlib_provider_resolves():
    provider = get_observability_provider(ObservabilityLayerConfig(provider="stdlib"))
    assert isinstance(provider, StdlibObservabilityProvider)


def test_otel_provider_resolves():
    # Building it makes no network calls; exporting happens in the background.
    from agentcrux.observability.otel_provider import OtelObservabilityProvider

    provider = get_observability_provider(ObservabilityLayerConfig(provider="otel"))
    assert isinstance(provider, OtelObservabilityProvider)


def test_otel_provider_missing_dependency_raises(monkeypatch):
    # Act as if the `otel` extra isn't installed.
    monkeypatch.delitem(factory._REGISTRY, "otel")
    with pytest.raises(MissingDependencyError, match="otel"):
        get_observability_provider(ObservabilityLayerConfig(provider="otel"))


def test_unknown_provider_raises():
    with pytest.raises(UnknownProviderError, match="noop"):
        get_observability_provider(ObservabilityLayerConfig(provider="does-not-exist"))
