"""Builds the embedding provider named in the config."""

from importlib import import_module

from ..config import EmbeddingLayerConfig
from ..errors import MissingDependencyError, UnknownProviderError
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import EmbeddingProvider
from .mock_provider import MockEmbeddingProvider

# Vendor SDKs are optional and slow to import, so they are loaded only when used.
_VENDORS = {
    "bedrock": "BedrockEmbeddingProvider",
    "gemini": "GeminiEmbeddingProvider",
    "openai": "OpenAIEmbeddingProvider",
}


def get_embedding_provider(
    config: EmbeddingLayerConfig,
    *,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> EmbeddingProvider:
    """Build an embedding provider that records every call to the given telemetry."""
    name = config.provider
    if name == "mock":
        return MockEmbeddingProvider(config, observability=observability, metrics=metrics)
    if name not in _VENDORS:
        choices = ", ".join(sorted([*_VENDORS, "mock"]))
        raise UnknownProviderError(f"Unknown embedding.provider {name!r}. Choose from: {choices}")
    try:
        module = import_module(f".{name}_provider", __package__)
    except ImportError as exc:
        raise MissingDependencyError(
            f'embedding.provider={name!r} needs the {name!r} extra: pip install "agentcrux[{name}]"'
        ) from exc
    return getattr(module, _VENDORS[name])(config, observability=observability, metrics=metrics)
