"""Talking to workflows in the terminal."""

import json
import secrets
import time
from collections.abc import Callable
from typing import Any

from dbos import DBOS, SetWorkflowID

from ..llm import Message
from ..tools import LATER, RUN_AGAIN, Decision, Reject, Respond
from ..workflows import OFFER, Question, answer, chat_messages, offer, open_questions

__all__ = ["chat"]


def chat(*workflows: Callable[..., Any]) -> None:
    """offer() these workflows, and talk to one of them until Ctrl-C.

    It asks before each call that needs approval. Runs that were left unfinished the last
    time come first, and those that still are at the end go on the next time.
    """
    offers = offer(*workflows)
    earlier: dict[str, list[Message]] = {}
    try:
        for run in DBOS.list_workflows(status=["PENDING", "ENQUEUED"], has_parent=False):
            if run.name != OFFER and run.app_version in (None, DBOS.application_version):
                sent = run.input["args"][0] if run.input and run.input["args"] else ""
                print(f"Going on with {_plain(run.workflow_id)}: {_plain(sent)}")
                _follow(run.workflow_id)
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


def _follow(id: str) -> None:
    """Wait for a run, and ask what it wants to know."""
    answered = set()
    while True:
        (run,) = DBOS.list_workflows(workflow_ids=[id])
        if run.status == "SUCCESS":
            reply = (
                run.output if isinstance(run.output, str) else json.dumps(run.output, default=str)
            )
            print(f"\n{run.name}: {_plain(reply)}")
            return
        if run.status not in ("PENDING", "ENQUEUED"):
            print(f"\n{run.name} failed: {_plain(run.error or run.status)}")
            return
        for question in open_questions():
            key = question.workflow_id, question.id
            # The runs that it started have its id and a number.
            if key not in answered and f"{question.workflow_id}-".startswith(f"{id}-"):
                decision = _ask(question)
                if decision is LATER:
                    print("It goes on waiting. You are asked again the next time you start this.")
                    return
                answer(question, decision)
                answered.add(key)
        time.sleep(0.1)


def _ask(question: Question) -> Decision:
    call = question.call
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
