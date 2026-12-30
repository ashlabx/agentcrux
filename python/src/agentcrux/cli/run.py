"""agentcrux run"""

import argparse
import os
import sys

from ..errors import MissingDependencyError


def has_terminal() -> bool:
    """Whether a person can type something."""
    if sys.stdin is None or not sys.stdin.isatty():
        return False
    if sys.platform != "win32":
        return True
    # There, NUL counts as a terminal too, which is what a program in the background gets.
    import ctypes
    import msvcrt

    handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdin.fileno()))
    return bool(ctypes.windll.kernel32.GetConsoleMode(handle, ctypes.byref(ctypes.c_ulong())))


def run_app(options: argparse.Namespace) -> int:
    try:
        from ..app import load_app
        from .chat import chat
    except ImportError as exc:
        raise MissingDependencyError(
            "agentcrux run needs the 'dbos' extra: pip install \"agentcrux[dbos]\""
        ) from exc
    app = load_app(options.folder)
    # Without a terminal, such as in the background, only other programs can send something.
    if has_terminal():
        with app:
            chat(*app.offered())
    else:
        app.serve()
    sys.stdout.flush()
    # A run that waits for a person has a thread that never ends. It is all on record.
    os._exit(0)
