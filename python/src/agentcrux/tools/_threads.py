import threading
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import copy_context
from typing import Any


def in_thread(function: Callable[..., Any], *args: Any) -> "Future[Any]":
    """Run a function in a new thread, with the caller's context variables.

    The thread is a daemon, unlike a pool's, so a tool that never returns can't
    keep the program from exiting.
    """
    future: Future[Any] = Future()
    future.set_running_or_notify_cancel()
    context = copy_context()

    def work() -> None:
        try:
            result = context.run(function, *args)
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    threading.Thread(target=work, daemon=True).start()
    return future
