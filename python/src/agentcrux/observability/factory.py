"""Builds the observability provider named in the config."""

from ..config import ObservabilityLayerConfig
from ..errors import MissingDependencyError, UnknownProviderError
from .base import ObservabilityProvider
from .noop_provider import NoopObservabilityProvider
from .stdlib_provider import StdlibObservabilityProvider

_REGISTRY: dict[str, type[ObservabilityProvider]] = {
    "noop": NoopObservabilityProvider,
    "stdlib": StdlibObservabilityProvider,
}

try:
    from .otel_provider import OtelObservabilityProvider
except ImportError:
    pass
else:
    _REGISTRY["otel"] = OtelObservabilityProvider


def get_observability_provider(
    config: ObservabilityLayerConfig | None = None,
) -> ObservabilityProvider:
    """Build an observability provider. With no config, it records nothing."""
    config = config or ObservabilityLayerConfig()
    if config.provider == "otel" and "otel" not in _REGISTRY:
        raise MissingDependencyError(
            "observability.provider='otel' needs the 'otel' extra: pip install \"agentcrux[otel]\""
        )
    provider_cls = _REGISTRY.get(config.provider)
    if provider_cls is None:
        raise UnknownProviderError(
            f"Unknown observability.provider {config.provider!r}. "
            f"Choose from: {', '.join(_REGISTRY)}"
        )
    return provider_cls(config)
