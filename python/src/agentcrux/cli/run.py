"""agentcrux run"""

import argparse
import os
import sys

from ..errors import MissingDependencyError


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
    if sys.stdin.isatty():
        with app:
            chat(*app.offered())
    else:
        app.serve()
    sys.stdout.flush()
    # A run that waits for a person has a thread that never ends. It is all on record.
    os._exit(0)
