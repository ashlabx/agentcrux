"""Talking to workflows in the terminal."""

import contextlib
import json
import logging
import secrets
import sys
import time
from collections.abc import Callable
from typing import Any

from dbos import DBOS, SetWorkflowID
from dbos import error as dbos_error

from ..errors import AgentCruxError
from ..llm import Message
from ..tools import LATER, RUN_AGAIN, Decision, Reject, Respond
from ..workflows import OFFER, Question, answer, chat_messages, offer, open_questions
from ..workflows.streaming import STREAM, Reader

__all__ = ["chat"]


def chat(*workflows: Callable[..., Any]) -> None:
    """offer() these workflows, and talk to one of them until Ctrl-C.

    It asks before each call that needs approval. Runs that were left unfinished the last
    time come first, and those that still are at the end go on the next time.
    """
    logging.getLogger("dbos").addFilter(_is_news)
    offers = offer(*workflows)
    earlier: dict[str, list[Message]] = {}
    try:
        for run in DBOS.list_workflows(status=["PENDING", "ENQUEUED"], has_parent=False):
            if run.name != OFFER and run.app_version in (None, DBOS.application_version):
                sent = run.input["args"][0] if run.input and run.input["args"] else ""
                print(f"Going on with {_plain(run.workflow_id)}: {_plain(sent)}")
                _follow(run.workflow_id, again=True)
                before = run.input["kwargs"].get("history", ()) if run.input else ()
                earlier[run.name] = [*before, *chat_messages(run.workflow_id)]
        if len(offers) > 1:
            for number, one in enumerate(offers, 1):
                print(f"{number}. {one['name']}  {one['about']}".rstrip())
            chosen = int(_choose("Which one?", [str(n + 1) for n in range(len(offers))])) - 1
        else:
            chosen = 0
        _talk(workflows[chosen], earlier.get(offers[chosen]["name"], []), **offers[chosen])
    except (KeyboardInterrupt, EOFError):
        print("\nStopping.", flush=True)


def _is_news(record: logging.LogRecord) -> bool:
    """Not if it is an error with a message of its own, as _follow() shows that."""
    error = record.exc_info[1] if record.exc_info else None
    return not isinstance(error, AgentCruxError)


def _talk(
    workflow: Callable[..., Any], earlier: list[Message], name: str, about: str, history: bool
) -> None:
    print(f"{name}: {about or 'Send a message.'}\nPress Ctrl-C to stop.")
    while True:
        text = input("\nYou: ").strip()
        if not text:
            continue
        with SetWorkflowID(f"{name}-{secrets.token_hex(3)}"):
            more = {"history": list(earlier)} if history else {}
            run = DBOS.start_workflow(workflow, text, **more)
        _follow(run.workflow_id)
        earlier += chat_messages(run.workflow_id)


class _Live:
    """Shows what an agent writes, and which tools it uses, while it works."""

    def __init__(self, id: str, name: str) -> None:
        self._id, self._name = id, name
        self._reader = Reader()
        self._read = 0
        self.text = ""
        """What the line that is being written has so far."""
        self._tools: set[str] = set()
        """The calls that are running."""
        self._waiting = ""
        """The line that says how long the model has been thinking."""
        self.start_waiting()

    def update(self, quiet: bool = False) -> None:
        """Show what is new. If `quiet`, only skip it."""
        entries = DBOS.read_stream(self._id, STREAM, offset=self._read, timeout_seconds=0)
        with contextlib.suppress(dbos_error.DBOSStreamTimeoutError):  # there is no more for now
            for entry in entries:
                self._read += 1
                for event in self._reader.read(entry):
                    if event.call:
                        change = (
                            self._tools.add if event.type == "tool_start" else self._tools.discard
                        )
                        change(event.call.id)
                    self.start_waiting()
                    # A workflow can have many agents. Its result is what counts.
                    if event.agent != self._name or quiet:
                        continue
                    if event.type == "text":
                        self._show(event.text)
                    elif event.type == "discard":
                        self.end_line(" [cut off, and starts again]")
                    elif event.type == "tool_start" and event.call:
                        self.end_line()
                        print(f"[{_plain(event.call.name)}]", flush=True)

    def start_waiting(self) -> None:
        """Count the time from now."""
        self._since = time.monotonic()

    def show_waiting(self) -> None:
        """Say that the model is thinking, if nothing else has been shown for a while."""
        seconds = int(time.monotonic() - self._since)
        # A tool may print something itself, and a file or a pipe can't take a line back.
        if seconds < 1 or self.text or self._tools or not sys.stdout.isatty():
            return
        line = f"{self._name} is thinking... {seconds} s"
        if line != self._waiting:
            print(f"\r{line}", end="", flush=True)
            self._waiting = line

    def _stop_waiting(self) -> None:
        if self._waiting:
            print(f"\r{' ' * len(self._waiting)}\r", end="", flush=True)
        self._waiting = ""

    def end_line(self, note: str = "") -> None:
        self._stop_waiting()
        if self.text:
            print(note, flush=True)
        self.text = ""

    def _show(self, text: str) -> None:
        if not self.text:
            self._stop_waiting()
            print(f"\n{self._name}: ", end="")
        print(_plain(text), end="", flush=True)
        self.text += text


def _follow(id: str, again: bool = False) -> None:
    """Wait for a run, and ask what it wants to know."""
    answered = set()
    live = None
    while True:
        # In this order, so that what came before a question or the end is shown before it.
        (run,) = DBOS.list_workflows(workflow_ids=[id])
        questions = open_questions()
        if live is None:
            live = _Live(id, run.name)
            live.update(quiet=again)  # it was shown the last time
        live.update()
        if run.status == "SUCCESS":
            if live.text and live.text == run.output:
                print()
                return
            live.end_line()
            reply = (
                run.output if isinstance(run.output, str) else json.dumps(run.output, default=str)
            )
            print(f"\n{run.name}: {_plain(reply)}")
            return
        if run.status not in ("PENDING", "ENQUEUED"):
            live.end_line()
            print(f"\n{run.name} failed: {_plain(run.error or run.status)}")
            return
        limits: dict[str | None, Decision] = {}
        for question in questions:
            key = question.workflow_id, question.id
            # The runs that it started have its id and a number.
            if key not in answered and f"{question.workflow_id}-".startswith(f"{id}-"):
                live.end_line()
                if question.limit in limits:  # several agents can reach one at the same time
                    decision = limits[question.limit]
                else:
                    decision = _ask(question)
                    if question.limit:
                        limits[question.limit] = decision
                if decision is LATER:
                    print("It goes on waiting. You are asked again the next time you start this.")
                    return
                answer(question, decision)
                answered.add(key)
                live.start_waiting()
        live.show_waiting()
        time.sleep(0.1)


def _ask(question: Question) -> Decision:
    call = question.call
    if question.limit:
        about, when = (_plain(question.asker), "on this task")
        if question.limit == "day":
            about, when = "This program", "today"
        spent, limit = call.arguments["spent"], call.arguments["limit"]
        print(f"\n{about} has spent {spent:.4g} {when}, and has reached the limit.")
        match _choose(f"Go on for another {limit:g}? [y]es, [n]o, [l]ater:", "ynl"):
            case "y":
                return True
            case "n":
                return False
        return LATER
    if call.interrupted:
        print(f"\n{_plain(call.name)} was interrupted, and may have run already:")
    else:
        print(f"\n{_plain(question.asker)} wants to run {_plain(call.name)}:")
    for name, value in call.arguments.items():
        print(f"  {_plain(name)}: {_plain(json.dumps(value, ensure_ascii=False))}")
    if call.interrupted:
        match _choose("Did it? [y]es, [n]o, run it again, [s]kip it, [l]ater:", "ynsl"):
            case "y":
                return Respond(input("What was the result? ").strip() or "It went through")
            case "n":
                return RUN_AGAIN
            case "s":
                return Reject(f"{call.name} was interrupted, and is not run again")
        return LATER
    match _choose("Run it? [y]es, [n]o, [l]ater:", "ynl"):
        case "y":
            return True
        case "n":
            reason = input("Why not? You can leave this empty: ").strip()
            return Reject(reason) if reason else False
    return LATER


def _choose(text: str, choices: Any) -> str:
    while True:
        reply = input(f"{text} ").strip().lower()
        for choice in choices:
            if reply and (reply == choice or choice.isalpha() and reply[0] == choice):
                return str(choice)


def _plain(value: Any) -> str:
    """Without what could change how a terminal shows the rest, as models write some of it."""
    return "".join(
        c if c.isprintable() or c in "\n\t" else "\N{REPLACEMENT CHARACTER}" for c in str(value)
    )
