"""What a person can answer when a tool call needs approval."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..llm import ToolCall


@dataclass(frozen=True)
class Edit:
    """Run the tool, but with some arguments changed. The model is told which."""

    arguments: dict[str, Any]
    """Only those to change. The others stay as they are."""


@dataclass(frozen=True)
class Reject:
    """Don't run the tool, and tell the model why."""

    reason: str


@dataclass(frozen=True)
class Respond:
    """Don't run the tool, and give the model this as its result."""

    text: str


class _Answer(Enum):
    LATER = "later"
    RUN_AGAIN = "run again"

    def __repr__(self) -> str:
        return self.name


LATER = _Answer.LATER
"""Pause the run, so that it can be continued once someone has answered."""
RUN_AGAIN = _Answer.RUN_AGAIN
"""Run a call that was interrupted, even though it may have run before. A plain
True doesn't do that, as it may be an old answer that is delivered twice."""

Decision = bool | Edit | Reject | Respond | _Answer
Approve = Callable[[ToolCall], Decision | Awaitable[Decision]]
