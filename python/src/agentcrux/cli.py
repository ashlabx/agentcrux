"""The agentcrux command: run agents, and test them on questions from your own files."""

import argparse
import importlib.util
import io
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .config import LLMLayerConfig
from .errors import AgentCruxError, ConfigError, MissingDependencyError
from .evaluation import (
    Case,
    DraftedCases,
    LLMJudgeProvider,
    draft_cases,
    evaluate,
    quotes_from,
)
from .llm import LLMProvider, get_llm_provider


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentcrux", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="chat with the agents of an agentcrux.toml")
    run.add_argument("folder", nargs="?", default=".")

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
    try:
        return {"run": _run, "draft": _draft, "review": _review, "check": _check}[options.command](
            options
        )
    except (AgentCruxError, OSError) as exc:
        print(f"agentcrux: {exc}", file=sys.stderr)
        return 2


def _run(options: argparse.Namespace) -> int:
    try:
        from .app import load_app
    except ImportError as exc:
        raise MissingDependencyError(
            "agentcrux run needs the 'dbos' extra: pip install \"agentcrux[dbos]\""
        ) from exc
    app = load_app(options.folder)
    # Without a terminal, such as in the background, only other programs can send something.
    app.chat() if sys.stdin.isatty() else app.serve()
    sys.stdout.flush()
    # A run that waits for a person has a thread that never ends. It is all on record.
    os._exit(0)


def _draft(options: argparse.Namespace) -> int:
    file = Path(options.tests)
    if file.exists():
        raise ConfigError(f"{file} already exists; choose another name with --tests")
    llm = _llm(options.model, options.base_url)
    found = draft_cases(llm, options.docs, count=options.count)
    for source, why in found.skipped.items():
        print(f"skipped {source}: {why}")
    if not found.cases:
        for question, why in found.rejected.items():
            print(f"thrown out: {question} ({why})")
        print("No question was good enough. Try again, or use a stronger model.")
        return 1
    found.docs = _seen_from(file.parent, options.docs)
    _save(file, found)
    print(f"{len(found.cases)} questions in {file}, {len(found.rejected)} thrown out")
    if guessable := sum(case.guessable for case in found.cases):
        print(f"{guessable} can be answered without the files; the review shows which")
    print("Next: agentcrux review")
    return 0


def _review(options: argparse.Namespace) -> int:
    file = Path(options.tests)
    found = _load(file)
    left = [case for case in found.cases if not case.approved]
    for number, case in enumerate(left, 1):
        print(f"\n{number} of {len(left)}: {case.question}")
        print(f"  answer: {case.answer}\n  needs:  {case.rule or ', '.join(case.must_have)}")
        print(f"  proof:  {case.quote!r} ({case.source})")
        if case.guessable:
            print("  note:   the model also got this right without the file")
        try:
            reply = input("Keep it? [y]es, [n]o, [l]ater, [q]uit: ").strip().lower()[:1]
        except EOFError:
            break
        if reply == "q":
            break
        if reply == "y":
            case.approved = True
        elif reply == "n":
            found.cases.remove(case)
        _save(file, found)
    approved = [case for case in found.cases if case.approved]
    judge = " --judge MODEL" if any(case.rule for case in approved) else ""
    print(f"\n{len(approved)} approved. Next: agentcrux check my_agent.py:ask{judge}")
    return 0


def _check(options: argparse.Namespace) -> int:
    found = _load(Path(options.tests))
    found.cases = [case for case in found.cases if case.approved]
    if not found.cases:
        raise ConfigError("no question is approved yet; run: agentcrux review")
    judge = LLMJudgeProvider(_llm(options.judge, options.base_url)) if options.judge else None
    unchecked = [case for case in found.cases if case.rule and judge is None]
    found.cases = [case for case in found.cases if case not in unchecked]
    cases = found.to_cases(judge)
    if not options.no_quotes:
        docs = options.docs or (found.docs and Path(options.tests).parent / found.docs)
        if not docs:
            raise ConfigError("say which files the answers must quote with --docs, or --no-quotes")
        quoted = quotes_from(docs)
        cases = [Case(case.question, [*case.checks, quoted]) for case in cases]
    agent = _function(options.agent)
    passed = True
    if cases:
        report = evaluate(agent, cases)
        print(report)
        passed = report.ok
        if any("it quotes nothing" in check.reason for r in report.results for check in r.checks):
            print("\nTell the agent to quote your files, or use --no-quotes")
    for case in unchecked:
        print(f"NOT CHECKED  {case.question}")
    if unchecked:
        print("Explanations need a model to judge them, such as --judge anthropic:claude-haiku-5-5")
    return 0 if passed and not unchecked else 1


def _seen_from(folder: Path, docs: str) -> str:
    """The path in a form that also works on other computers, if there is one."""
    try:
        return Path(os.path.relpath(Path(docs).expanduser(), folder)).as_posix()
    except ValueError:  # on another drive
        return str(Path(docs).absolute())


def _llm(name: str, base_url: str | None) -> LLMProvider:
    provider, _, model = name.partition(":")
    return get_llm_provider(
        LLMLayerConfig(provider=provider, model=model or None, base_url=base_url)
    )


def _function(name: str) -> Callable[[str], Any]:
    path, _, function = name.rpartition(":")
    file = Path(path)
    if not path or not file.is_file():
        raise ConfigError(f"the agent looks like my_agent.py:ask, not {name}")
    spec = importlib.util.spec_from_file_location(file.stem, file)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.path.insert(0, str(file.parent.absolute()))  # for what it imports
    spec.loader.exec_module(module)
    found = getattr(module, function, None)
    if not callable(found):
        raise ConfigError(f"{file} has no function called {function}")
    return found


def _load(file: Path) -> DraftedCases:
    if not file.exists():
        raise ConfigError(f"there is no {file} yet; run: agentcrux draft")
    try:
        return DraftedCases.model_validate_json(file.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ConfigError(f"{file} doesn't hold questions from agentcrux draft: {exc}") from exc


def _save(file: Path, found: DraftedCases) -> None:
    text = json.dumps(found.model_dump(mode="json"), indent=2, ensure_ascii=False)
    file.write_text(text + "\n", encoding="utf-8")
