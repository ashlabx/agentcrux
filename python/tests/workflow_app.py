"""A program with one workflow, for test_dbos.py. It can kill itself wherever that matters.

    python workflow_app.py FOLDER [POINT]

What it really did is in FOLDER/done. It prints the result, and what people were asked.
"""

import itertools
import os
import sys
import threading
import time
from pathlib import Path

from dbos import DBOS, SetWorkflowID

from agentcrux import (
    RUN_AGAIN,
    ConversationsLayerConfig,
    Respond,
    ToolCall,
    get_conversation_provider,
    tool,
)
from agentcrux.llm import MockLLMProvider
from agentcrux.workflows import agent_step, answer, open_questions, run_once

folder = Path(sys.argv[1])
kill_at = int(sys.argv[2]) if len(sys.argv) > 2 else None
points = itertools.count(1)


def maybe_die():
    if next(points) == kill_at:
        os._exit(9)


def do(what):
    maybe_die()
    with open(folder / "done", "a") as file:
        file.write(what + "\n")
    maybe_die()


def was_done(what):
    return (folder / "done").exists() and what in (folder / "done").read_text().split()


chats = get_conversation_provider(ConversationsLayerConfig(path=folder / "chats.db"))
save = chats.save


def save_or_die(chat, messages):
    save(chat, messages)
    maybe_die()


chats.save = save_or_die


@tool(repeatable=True)
def look() -> str:
    """Look."""
    return "seen"


@tool
def refund(amount: int) -> str:
    """Refund."""
    do("refund")
    return "refunded"


@run_once
def email(text):
    do("email")
    return f"sent {text}"


SCRIPT = [
    ToolCall(id="1", name="look", arguments={}),
    ToolCall(id="2", name="refund", arguments={"amount": 5}),
    "Done",
]


class Script(MockLLMProvider):
    """Gives the reply that belongs to where the chat is."""

    def call(self, request):
        done = sum(message.role == "assistant" for message in request.messages)
        return MockLLMProvider(replies=SCRIPT[done:]).call(request)


@DBOS.workflow()
def handle():
    run = agent_step(Script(), "Go", [look, refund], chats=chats, parallel=False)
    return email(run.text)


asked = []


def person():
    while True:
        for question in open_questions():
            name = question.call.name
            asked.append(name)
            result = {"refund": "refunded", "email": "sent Done"}[name]
            answer(question, Respond(result) if was_done(name) else RUN_AGAIN)
            while question in open_questions():
                time.sleep(0.02)
        time.sleep(0.02)


DBOS(
    config={
        "name": "workflow-app",
        "system_database_url": f"sqlite:///{(folder / 'dbos.db').as_posix()}",
        "application_version": "1",
        "log_level": "CRITICAL",
        "run_admin_server": False,
    }
)
DBOS.launch()
threading.Thread(target=person, daemon=True).start()
with SetWorkflowID("w"):
    result = DBOS.start_workflow(handle).get_result()
print(result, *asked, flush=True)
os._exit(0)
