"""Discards everything. This is the default."""

from typing import Any

from .._telemetry import check_keys
from ..config import MetricsLayerConfig
from .base import MetricsProvider


class NoopMetricsProvider(MetricsProvider):
    def __init__(self, config: MetricsLayerConfig | None = None) -> None:
        pass

    def increment(self, name: str, value: float = 1, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)

    def gauge(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)

    def observe(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
