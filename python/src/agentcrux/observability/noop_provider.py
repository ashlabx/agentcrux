"""Discards everything. This is the default."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from .._telemetry import check_keys
from ..config import ObservabilityLayerConfig
from .base import ObservabilityProvider, Span


class NoopObservabilityProvider(ObservabilityProvider):
    def __init__(self, config: ObservabilityLayerConfig | None = None) -> None:
        pass

    def log_event(self, event: str, *, level: str = "INFO", **fields: Any) -> None:
        check_keys(fields)

    @contextmanager
    def start_span(self, name: str, /, **attrs: Any) -> Iterator[Span]:
        check_keys(attrs)
        yield Span()
