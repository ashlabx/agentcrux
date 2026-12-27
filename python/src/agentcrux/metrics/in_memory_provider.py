"""Keeps metrics in memory, for tests, notebooks and local runs.

Each combination of tags is its own series, stored as `name{key=value,...}`.
Every sample is kept, so use another provider for long-running processes.
"""

from collections import defaultdict
from threading import Lock
from typing import Any

from .._telemetry import check_keys, level_value
from ..config import MetricsLayerConfig
from .base import MetricsProvider


def _series(name: str, tags: dict[str, Any]) -> str:
    if not tags:
        return name
    return f"{name}{{{','.join(f'{k}={v}' for k, v in sorted(tags.items()))}}}"


class InMemoryMetricsProvider(MetricsProvider):
    def __init__(self, config: MetricsLayerConfig | None = None) -> None:
        self.counters: dict[str, float] = defaultdict(float)
        self.gauges: dict[str, float] = {}
        self.observations: dict[str, list[float]] = defaultdict(list)
        self._threshold = level_value((config or MetricsLayerConfig()).level)
        self._lock = Lock()

    def increment(self, name: str, value: float = 1, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            with self._lock:
                self.counters[_series(name, tags)] += value

    def gauge(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            with self._lock:
                self.gauges[_series(name, tags)] = value

    def observe(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        check_keys(tags)
        if level_value(level) >= self._threshold:
            with self._lock:
                self.observations[_series(name, tags)].append(value)

    def snapshot(self) -> dict[str, Any]:
        """A copy of everything recorded so far, as plain dicts."""
        with self._lock:
            return {
                "counters": dict(self.counters),
                "gauges": dict(self.gauges),
                "observations": {k: list(v) for k, v in self.observations.items()},
            }
