"""Hooks may be async functions in async calls, but not in sync ones."""

import inspect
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
