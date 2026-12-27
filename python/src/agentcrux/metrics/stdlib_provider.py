"""Writes one JSON line per metric through the stdlib "agentcrux" logger.

Lines go to stderr unless the application has configured logging itself.
"""

from typing import Any

from .._telemetry import check_keys, level_value, prepare_logger, write_json_line
from ..config import MetricsLayerConfig
from .base import MetricsProvider


class StdlibMetricsProvider(MetricsProvider):
    def __init__(self, config: MetricsLayerConfig | None = None) -> None:
        prepare_logger()
        self._threshold = level_value((config or MetricsLayerConfig()).level)

    def _write(self, kind: str, name: str, value: float, level: str, tags: dict[str, Any]) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            write_json_line(f"metric.{kind}", level, {**tags, "name": name, "value": value})

    def increment(self, name: str, value: float = 1, *, level: str = "INFO", **tags: Any) -> None:
        self._write("increment", name, value, level, tags)

    def gauge(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        self._write("gauge", name, value, level, tags)

    def observe(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        self._write("observe", name, value, level, tags)
