"""A program for test_streaming.py, with an agent that can be killed wherever that matters.

    python streaming_app.py FOLDER [POINT]

It prints the events of its run.
"""

import dataclasses
import itertools
import json
import os
import sys
from pathlib import Path

from dbos import DBOS, SetWorkflowID

from agentcrux import ConversationsLayerConfig, ToolCall, get_conversation_provider, tool
from agentcrux.llm import LLMResponse, MockLLMProvider, StreamEvent
from agentcrux.workflows import agent_step, run_events, streaming

folder = Path(sys.argv[1])
kill_at = int(sys.argv[2]) if len(sys.argv) > 2 else None
points = itertools.count(1)
streaming._WRITE_EVERY = 0  # every piece counts here


def maybe_die():
    if next(points) == kill_at:
        os._exit(9)


chats = get_conversation_provider(ConversationsLayerConfig(path=folder / "chats.db"))
save, write = chats.save, DBOS.write_stream


def save_or_die(chat, messages):
    maybe_die()
    save(chat, messages)
    maybe_die()


def write_or_die(*args):
    write(*args)
    maybe_die()


chats.save = save_or_die
DBOS.write_stream = write_or_die


class LLM(MockLLMProvider):
    """Writes in pieces, and says the same after a restart."""

    def _stream(self, request):
        first = not any(message.role == "tool" for message in request.messages)
        text = "Let me look. " if first else "It is there, as you said."
        calls = [ToolCall(id="1", name="look", arguments={})] if first else []
        for start in range(0, len(text), 9):
            yield StreamEvent(text=text[start : start + 9])
        reason = "tool_use" if first else "stop"
        yield StreamEvent(response=LLMResponse(text=text, stop_reason=reason, tool_calls=calls))


@tool(repeatable=True)
def look() -> str:
    """Look."""
    maybe_die()
    return "seen"


@DBOS.workflow()
def work(text):
    return agent_step(LLM(), text, [look], chats=chats, stream=True).text


if __name__ == "__main__":
    DBOS(
        config={
            "name": "streaming-app",
            "system_database_url": f"sqlite:///{(folder / 'dbos.db').as_posix()}",
            "log_level": "CRITICAL",
            "run_admin_server": False,
        }
    )
    DBOS.launch()
    with SetWorkflowID("w"):
        DBOS.start_workflow(work, "Is it there?")
    print(json.dumps([dataclasses.asdict(event) | {"call": None} for event in run_events("w")]))
    DBOS.destroy()
