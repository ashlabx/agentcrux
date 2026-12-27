"""Builds the metrics provider named in the config."""

from ..config import MetricsLayerConfig
from ..errors import MissingDependencyError, UnknownProviderError
from .base import MetricsProvider
from .in_memory_provider import InMemoryMetricsProvider
from .noop_provider import NoopMetricsProvider
from .stdlib_provider import StdlibMetricsProvider

_REGISTRY: dict[str, type[MetricsProvider]] = {
    "noop": NoopMetricsProvider,
    "in_memory": InMemoryMetricsProvider,
    "stdlib": StdlibMetricsProvider,
}

try:
    from .otel_provider import OtelMetricsProvider
except ImportError:
    pass
else:
    _REGISTRY["otel"] = OtelMetricsProvider


def get_metrics_provider(
    config: MetricsLayerConfig | None = None,
) -> MetricsProvider:
    """Build a metrics provider. With no config, it records nothing."""
    config = config or MetricsLayerConfig()
    if config.provider == "otel" and "otel" not in _REGISTRY:
        raise MissingDependencyError(
            "metrics.provider='otel' needs the 'otel' extra: pip install \"agentcrux[otel]\""
        )
    provider_cls = _REGISTRY.get(config.provider)
    if provider_cls is None:
        raise UnknownProviderError(
            f"Unknown metrics.provider {config.provider!r}. Choose from: {', '.join(_REGISTRY)}"
        )
    return provider_cls(config)
