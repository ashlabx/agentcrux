"""Builds the judge named in the config."""

from ..config import JudgeLayerConfig
from ..errors import ConfigError, UnknownProviderError
from ..llm import LLMProvider, get_llm_provider
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import JudgeProvider
from .llm_provider import LLMJudgeProvider
from .mock_provider import MockJudgeProvider


def get_judge_provider(
    config: JudgeLayerConfig | None = None,
    *,
    llm: LLMProvider | None = None,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> JudgeProvider:
    """Build a judge. `llm` is the model that judges, unless the config names one."""
    config = config or JudgeLayerConfig()
    if config.provider == "llm":
        if config.llm is not None:
            llm = get_llm_provider(config.llm, observability=observability, metrics=metrics)
        if llm is None:
            raise ConfigError("a judge needs a model: pass `llm`, or set it in the config")
        return LLMJudgeProvider(llm)
    if config.provider == "mock":
        return MockJudgeProvider()
    raise UnknownProviderError(
        f"Unknown judge.provider {config.provider!r}. Choose from: llm, mock"
    )
