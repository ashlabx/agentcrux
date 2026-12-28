"""The tools interface: which tools exist, and how to run one."""

import asyncio
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel

from ..llm import Tool
from ._threads import in_thread

ToolErrorKind = Literal[
    "unknown_tool", "invalid_arguments", "blocked", "declined", "timeout", "failed"
]


class ToolResult(BaseModel):
    """What a tool returned, or why it didn't."""

    output: Any = None
    """The return value. After an error, a message for the model."""
    error: ToolErrorKind | None = None
    duration_ms: float = 0


class InvalidArguments(Exception):
    """The arguments don't fit the tool. The message is shown to the model."""


class ToolProvider(ABC):
    """A source of tools."""

    @abstractmethod
    def list_tools(self) -> list[Tool]:
        """The tools on offer."""

    @abstractmethod
    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        """Run a tool. A failing tool gives a ToolResult with `error` set."""

    def check_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Return the arguments, tidied if need be, or raise InvalidArguments.
        By default nothing is checked."""
        return arguments

    def needs_approval(self, name: str) -> bool:
        """Whether a person must agree to each call. Yes, unless a provider
        knows the tool is safe."""
        return True

    def is_repeatable(self, name: str) -> bool:
        """Whether a call that was interrupted may simply be made again. No, unless
        a provider knows that it does no harm."""
        return False

    def has_time_limit(self, name: str) -> bool:
        """Whether run_tools() should give up on the tool after its `timeout`."""
        return True

    async def alist_tools(self) -> list[Tool]:
        return await asyncio.wrap_future(in_thread(self.list_tools))

    async def acall_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return await asyncio.wrap_future(in_thread(self.call_tool, name, arguments))
