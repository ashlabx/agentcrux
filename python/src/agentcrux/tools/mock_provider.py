"""Fake tools for tests. Every call is kept in `calls`.

MockToolProvider({"search": ["result one"], "send": ConnectionError("offline")})
"""

from collections.abc import Mapping
from typing import Any

from ..llm import Tool
from .base import ToolProvider, ToolResult


class MockToolProvider(ToolProvider):
    def __init__(self, results: Mapping[str, Any] | None = None) -> None:
        """`results` maps each tool's name to what it returns, or raises."""
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._results = dict(results or {})

    def list_tools(self) -> list[Tool]:
        schema = {"type": "object", "properties": {}}
        return [
            Tool(name=name, description=f"Mock of {name}.", input_schema=schema)
            for name in self._results
        ]

    def needs_approval(self, name: str) -> bool:
        return False

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((name, arguments))
        result = self._results[name]
        if isinstance(result, Exception):
            return ToolResult(output=f"{type(result).__name__}: {result}", error="failed")
        return ToolResult(output=result)
