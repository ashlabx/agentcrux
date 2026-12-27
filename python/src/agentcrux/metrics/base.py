"""The metrics interface: counters, gauges and distributions."""

from abc import ABC, abstractmethod
from typing import Any


class MetricsProvider(ABC):
    """Records numbers, optionally tagged. Implementations must call check_keys() first.

    `level` works as it does for observability events: calls below the
    configured level are dropped.
    """

    @abstractmethod
    def increment(self, name: str, value: float = 1, *, level: str = "INFO", **tags: Any) -> None:
        """Add to a counter that only goes up, e.g. increment("tool.calls", tool="search")."""

    @abstractmethod
    def gauge(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        """Record a current value that can go up or down, e.g. gauge("queue.depth", 3)."""

    @abstractmethod
    def observe(self, name: str, value: float, *, level: str = "INFO", **tags: Any) -> None:
        """Record one sample of a distribution, e.g. observe("llm.output_tokens", 128)."""

    def shutdown(self) -> None:
        """Send anything still buffered. Call it before a short-lived program exits."""
