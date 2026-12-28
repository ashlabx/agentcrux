"""Tools that are Python functions in this program."""

from collections.abc import Callable, Iterable
from typing import Any

from ..errors import ConfigError
from ..llm import Tool
from .base import InvalidArguments, ToolProvider, ToolResult
from .function_tool import FunctionTool


class LocalToolProvider(ToolProvider):
    def __init__(self, tools: Iterable[FunctionTool | Callable[..., Any]] = ()) -> None:
        self._tools: dict[str, FunctionTool] = {}
        for function in tools:
            self.add(function)

    def add(self, function: FunctionTool | Callable[..., Any]) -> None:
        """Add a function, whether or not it is marked with @tool."""
        added = function if isinstance(function, FunctionTool) else FunctionTool(function)
        if added.name in self._tools:
            raise ConfigError(f"two tools are named {added.name!r}")
        self._tools[added.name] = added

    def list_tools(self) -> list[Tool]:
        return [function.definition() for function in self._tools.values()]

    def needs_approval(self, name: str) -> bool:
        return self._tools[name].needs_approval

    def is_repeatable(self, name: str) -> bool:
        return self._tools[name].repeatable

    def has_time_limit(self, name: str) -> bool:
        return self._tools[name].has_time_limit

    def check_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._tools[name].check_arguments(arguments)

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            return ToolResult(output=self._tools[name].run(arguments))
        except Exception as exc:
            return _failure(name, exc)

    async def acall_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            return ToolResult(output=await self._tools[name].arun(arguments))
        except Exception as exc:
            return _failure(name, exc)


def _failure(name: str, exc: Exception) -> ToolResult:
    if isinstance(exc, KeyError) and exc.args == (name,):
        return ToolResult(output=f"There is no tool named {name!r}.", error="unknown_tool")
    if isinstance(exc, InvalidArguments):
        return ToolResult(output=str(exc), error="invalid_arguments")
    return ToolResult(output=f"{type(exc).__name__}: {exc}", error="failed")
