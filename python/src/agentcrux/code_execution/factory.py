"""Builds the code execution provider named in the config."""

from ..config import CodeExecutionLayerConfig
from ..errors import UnknownProviderError
from ..metrics import MetricsProvider
from ..observability import ObservabilityProvider
from .base import CodeExecutionProvider


def get_code_execution_provider(
    config: CodeExecutionLayerConfig | None = None,
    *,
    observability: ObservabilityProvider | None = None,
    metrics: MetricsProvider | None = None,
) -> CodeExecutionProvider:
    """Build a code execution provider. With no config, one that uses Docker.

    Raises SandboxError if Docker isn't running. The first use of an image
    downloads it, which can take a few minutes.
    """
    config = config or CodeExecutionLayerConfig()
    if config.provider == "docker":
        from .docker_provider import DockerCodeExecutionProvider

        return DockerCodeExecutionProvider(config, observability=observability, metrics=metrics)
    if config.provider == "mock":
        from .mock_provider import MockCodeExecutionProvider

        return MockCodeExecutionProvider()
    raise UnknownProviderError(
        f"Unknown code_execution.provider {config.provider!r}. Choose from: docker, mock"
    )
