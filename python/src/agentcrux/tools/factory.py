"""Builds the tool provider named in the config."""

from importlib import import_module

from ..config import ToolsLayerConfig
from ..errors import ConfigError, MissingDependencyError, UnknownProviderError
from .base import ToolProvider

_PROVIDERS = {
    "a2a": "A2AToolProvider",
    "local": "LocalToolProvider",
    "mcp": "McpToolProvider",
    "mock": "MockToolProvider",
}


def get_tool_provider(config: ToolsLayerConfig | None = None) -> ToolProvider:
    """Build a tool provider. With no config, an empty LocalToolProvider."""
    config = config or ToolsLayerConfig()
    name = config.provider
    if name not in _PROVIDERS:
        raise UnknownProviderError(
            f"Unknown tools.provider {name!r}. Choose from: {', '.join(_PROVIDERS)}"
        )
    try:
        module = import_module(f".{name}_provider", __package__)
    except ImportError as exc:
        raise MissingDependencyError(
            f'tools.provider={name!r} needs the {name!r} extra: pip install "agentcrux[{name}]"'
        ) from exc
    try:
        return getattr(module, _PROVIDERS[name])(**config.extra)
    except TypeError as exc:
        raise ConfigError(f"bad tools.extra for provider={name!r}: {exc}") from exc
