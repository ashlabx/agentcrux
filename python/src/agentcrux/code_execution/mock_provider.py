"""Runs nothing. For tests."""

from collections.abc import Iterable, Mapping

from .base import CodeExecutionProvider, CodeResult


class MockCodeExecutionProvider(CodeExecutionProvider):
    """Gives `results` in turn, then empty ones. `runs` has the code it was given."""

    def __init__(self, results: Iterable[CodeResult | str] = ()) -> None:
        self._results = list(results)
        self.runs: list[str] = []

    def run(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        self.runs.append(code)
        result = self._results.pop(0) if self._results else CodeResult()
        return CodeResult(result) if isinstance(result, str) else result
