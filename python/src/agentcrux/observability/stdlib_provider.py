"""Writes one JSON line per event through the stdlib "agentcrux" logger.

Lines go to stderr unless the application has configured logging itself. A span
writes `<name>.start`, then `<name>.end` or `<name>.error`.
"""

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .._telemetry import check_keys, level_value, prepare_logger, write_json_line
from ..config import ObservabilityLayerConfig
from .base import ObservabilityProvider, Span


class StdlibObservabilityProvider(ObservabilityProvider):
    def __init__(self, config: ObservabilityLayerConfig | None = None) -> None:
        prepare_logger()
        self._threshold = level_value((config or ObservabilityLayerConfig()).level)

    def _write(self, event: str, level: str, fields: dict[str, Any]) -> None:
        if level_value(level) >= self._threshold:
            write_json_line(event, level, fields)

    def log_event(self, event: str, *, level: str = "INFO", **fields: Any) -> None:
        check_keys(fields)
        self._write(event, level, fields)

    @contextmanager
    def start_span(self, name: str, /, **attrs: Any) -> Iterator[Span]:
        check_keys(attrs)
        self._write(f"{name}.start", "INFO", attrs)
        span = Span()
        start = time.perf_counter()

        def elapsed() -> float:
            return round((time.perf_counter() - start) * 1000, 2)

        try:
            yield span
        except BaseException as exc:  # includes task cancellation and Ctrl-C
            outcome = {
                "duration_ms": elapsed(),
                "error": str(exc),
                "error_type": type(exc).__name__,
            }
            self._write(f"{name}.error", "ERROR", {**attrs, **span.attrs, **outcome})
            raise
        self._write(f"{name}.end", "INFO", {**attrs, **span.attrs, "duration_ms": elapsed()})
