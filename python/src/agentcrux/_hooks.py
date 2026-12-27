"""Run your own code before and after a provider's calls.

Hooks may be async functions in async calls, but not in sync ones.
"""

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from .errors import ConfigError


def settle(value: Any) -> Any:
    """A hook's result, in a sync call."""
    if inspect.isawaitable(value):
        if inspect.iscoroutine(value):
            value.close()
        raise ConfigError("async hooks need the async version of this method")
    return value


async def asettle(value: Any) -> Any:
    """A hook's result, in an async call."""
    return await value if inspect.isawaitable(value) else value


@dataclass(frozen=True)
class Call:
    """A call to a provider, as hooks see it."""

    operation: str
    """The method's name, e.g. "add". The async version has the same name."""
    arguments: dict[str, Any]
    """All arguments, by name."""

    def replace(self, **arguments: Any) -> "Call":
        """The same call with some arguments changed."""
        return Call(self.operation, {**self.arguments, **arguments})


Before = Callable[[Call], Call | None | Awaitable[Call | None]]
After = Callable[[Call, Any, Exception | None], Any]


class Hooked:
    """What the wrappers that run hooks have in common.

    `before(call)` may return a changed call, or raise to stop it.

    `after(call, result, error)` gets the result or the error, and may return a
    changed result. To leave the result as it is, return None.
    """

    def __init__(
        self, provider: Any, *, before: Before | None = None, after: After | None = None
    ) -> None:
        self._provider = provider
        self._before = before or (lambda call: None)
        self._after = after or (lambda call, result, error: None)

    def _run(self, operation: str, **arguments: Any) -> Any:
        call = Call(operation, arguments)
        call = settle(self._before(call)) or call
        try:
            result = getattr(self._provider, operation)(**call.arguments)
        except Exception as exc:
            settle(self._after(call, None, exc))
            raise
        changed = settle(self._after(call, result, None))
        return result if changed is None else changed

    async def _arun(self, operation: str, **arguments: Any) -> Any:
        call = Call(operation, arguments)
        call = await asettle(self._before(call)) or call
        try:
            result = await getattr(self._provider, f"a{operation}")(**call.arguments)
        except Exception as exc:
            await asettle(self._after(call, None, exc))
            raise
        changed = await asettle(self._after(call, result, None))
        return result if changed is None else changed
