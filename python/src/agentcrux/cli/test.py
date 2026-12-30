"""agentcrux test"""

import argparse
import os
from pathlib import Path

from ..errors import MissingDependencyError
from ..evaluation import CaseResult

_SIGNS = {"passed": ".", "failed": "F", "error": "E"}


def test_app(options: argparse.Namespace) -> int:
    try:
        from ..app import App
        from ..app.testing import run_tests
    except ImportError as exc:
        raise MissingDependencyError(
            "agentcrux test needs the 'dbos' extra: pip install \"agentcrux[dbos]\""
        ) from exc

    def show(result: CaseResult) -> None:
        print(_SIGNS[result.status], end="", flush=True)

    os.chdir(Path(options.folder))
    app = App.from_config()
    try:
        report = run_tests(app, repeat=options.repeat, parallel=options.parallel, on_result=show)
    finally:
        app.close()
    print(f"\n\n{report}")
    return 0 if report.ok else 1
