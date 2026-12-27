"""Builds the context provider named in the config."""

from ..config import ContextLayerConfig
from ..errors import UnknownProviderError
from ..llm import LLMProvider, get_llm_provider
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import ContextProvider
from .drop_provider import DropContextProvider
from .summarize_provider import SummarizeContextProvider

_PROVIDERS = {"drop": DropContextProvider, "summarize": SummarizeContextProvider}


def get_context_provider(
    config: ContextLayerConfig,
    *,
    llm: LLMProvider | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> ContextProvider:
    """Build a context provider. `llm` writes the summaries, unless the config
    names a model of its own for that."""
    if config.provider not in _PROVIDERS:
        raise UnknownProviderError(
            f"Unknown context.provider {config.provider!r}. Choose from: {', '.join(_PROVIDERS)}"
        )
    telemetry = {"observability": observability, "metrics": metrics}
    if config.llm is not None:
        llm = get_llm_provider(config.llm, **telemetry)
    return _PROVIDERS[config.provider](config.max_tokens, config.keep_tokens, llm=llm, **telemetry)
