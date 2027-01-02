"""The agentcrux command: run agents, and test them on questions from your own files."""

import argparse
import io
import sys

from ..errors import AgentCruxError
from .evaluate import check_agent, draft_tests, review_tests
from .new import MODELS, new_app
from .run import run_app
from .test import test_app

__all__ = ["main"]


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentcrux", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser("new", help="make a small agent to start from")
    new.add_argument("name", nargs="?", help="of the agent, and of the folder it goes in")
    new.add_argument(
        "--model", choices=MODELS, default="demo", help="demo needs no key, and isn't a real model"
    )

    run = commands.add_parser("run", help="chat with the agents of an agentcrux.toml")
    run.add_argument("folder", nargs="?", default=".")

    test = commands.add_parser("test", help="run the tests in tests.toml, without doing harm")
    test.add_argument("folder", nargs="?", default=".")
    test.add_argument("--repeat", type=int, default=1, help="how often to run each test")
    test.add_argument("--parallel", type=int, default=1, help="how many to run at the same time")

    draft = commands.add_parser("draft", help="have a model write test questions from files")
    draft.add_argument("docs", help="a file or folder")
    draft.add_argument("--model", required=True, help="such as anthropic:claude-opus-5-6")
    draft.add_argument("--base-url", help="for a local model, such as http://localhost:11434/v1")
    draft.add_argument("--count", type=int, default=10)
    draft.add_argument("--tests", default="tests.json", help="where to keep them")

    review = commands.add_parser("review", help="approve the questions one by one")
    review.add_argument("--tests", default="tests.json")

    check = commands.add_parser("check", help="ask an agent the approved questions")
    check.add_argument("agent", help="a function that answers a question, such as my_agent.py:ask")
    check.add_argument("--tests", default="tests.json")
    check.add_argument("--docs", help="the files that answers must quote, if they have moved")
    check.add_argument("--no-quotes", action="store_true", help="answers needn't quote the files")
    check.add_argument(
        "--judge", metavar="MODEL", help="judges explanations, such as anthropic:claude-haiku-5-5"
    )
    check.add_argument("--base-url", help="where the judge runs, if it is a local model")

    options = parser.parse_args(arguments)
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # Windows can't always show every character
    run_command = {
        "new": new_app,
        "run": run_app,
        "test": test_app,
        "draft": draft_tests,
        "review": review_tests,
        "check": check_agent,
    }[options.command]
    try:
        return run_command(options)
    except (AgentCruxError, OSError) as exc:
        print(f"agentcrux: {exc}", file=sys.stderr)
        return 2
