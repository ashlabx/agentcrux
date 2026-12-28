"""What a person can answer when a tool call needs approval."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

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


class _Later(Enum):
    LATER = "later"

    def __repr__(self) -> str:
        return "LATER"


LATER = _Later.LATER
"""Pause the run, so that it can be continued once someone has answered."""

Decision = bool | Edit | Reject | Respond | Literal[_Later.LATER]
Approve = Callable[[ToolCall], Decision | Awaitable[Decision]]
