"""The observability interface: structured events and timed spans."""

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any

from .._telemetry import check_keys


class Span:
    """A running span. Use set() for results known only once the work is done."""

    def __init__(self) -> None:
        self.attrs: dict[str, Any] = {}

    def set(self, **attrs: Any) -> None:
        check_keys(attrs)
        self.attrs.update(attrs)


class ObservabilityProvider(ABC):
    """Records what an agent does. Implementations must call check_keys() first."""

    @abstractmethod
    def log_event(self, event: str, *, level: str = "INFO", **fields: Any) -> None:
        """Record one event, e.g. log_event("llm.call", provider="anthropic").

        `level` is DEBUG, INFO, WARNING, ERROR or CRITICAL, in any case. Events
        below the configured level are dropped.
        """

    @abstractmethod
    def start_span(self, name: str, /, **attrs: Any) -> AbstractContextManager[Span]:
        """Time a block of work and record whether it failed:

            with observability.start_span("llm.complete", provider="anthropic") as span:
                ...
                span.set(output_tokens=12)

        Exceptions are recorded and always propagate.
        """

    def shutdown(self) -> None:
        """Send anything still buffered. Call it before a short-lived program exits."""
