"""Run your own code before and after every call to a code execution provider."""

from collections.abc import Mapping

from .._hooks import Hooked
from .base import CodeExecutionProvider, CodeResult


class HookedCodeExecutionProvider(Hooked, CodeExecutionProvider):
    """Wraps any provider. See Hooked for what `before` and `after` may do."""

    @property
    def network(self) -> bool:
        return self._provider.network

    def run(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        return self._run("run", code=code, files=files)

    async def arun(self, code: str, *, files: Mapping[str, bytes] | None = None) -> CodeResult:
        return await self._arun("run", code=code, files=files)
