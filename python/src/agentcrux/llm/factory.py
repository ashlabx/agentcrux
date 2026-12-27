"""Builds the LLM provider named in the config."""

from importlib import import_module

from ..config import LLMLayerConfig
from ..errors import MissingDependencyError, UnknownProviderError
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import LLMProvider
from .fallback_provider import FallbackLLMProvider
from .mock_provider import MockLLMProvider

# Vendor SDKs are optional and slow to import, so they are loaded only when used.
_VENDORS = {
    "anthropic": "AnthropicLLMProvider",
    "bedrock": "BedrockLLMProvider",
    "gemini": "GeminiLLMProvider",
    "openai": "OpenAILLMProvider",
}


def get_llm_provider(
    config: LLMLayerConfig,
    *,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> LLMProvider:
    """Build an LLM provider that records every call to the given telemetry."""
    name = config.provider
    if name == "mock":
        return MockLLMProvider(config, observability=observability, metrics=metrics)
    if name == "fallback":
        providers = [
            get_llm_provider(entry, observability=observability, metrics=metrics)
            for entry in config.providers
        ]
        return FallbackLLMProvider(providers, observability=observability, metrics=metrics)
    if name not in _VENDORS:
        choices = ", ".join(sorted([*_VENDORS, "fallback", "mock"]))
        raise UnknownProviderError(f"Unknown llm.provider {name!r}. Choose from: {choices}")
    try:
        module = import_module(f".{name}_provider", __package__)
    except ImportError as exc:
        raise MissingDependencyError(
            f"llm.provider={name!r} needs the {name!r} extra: pip install 'agentcrux[{name}]'"
        ) from exc
    return getattr(module, _VENDORS[name])(config, observability=observability, metrics=metrics)
