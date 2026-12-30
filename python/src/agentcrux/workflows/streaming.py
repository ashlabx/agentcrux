"""Showing what a run does while it works."""

import json
import time
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from dbos import DBOS, DBOSClient

from ..errors import ConfigError
from ..llm import Message, ToolCall
from ..tools.runner import ToolEvent, to_text

STREAM = "agentcrux"
"""The name of the DBOS stream that the events are in."""

_WRITE_EVERY = 0.1
"""Seconds. A model writes many small pieces, and each write goes to the disk."""
_READ_EVERY = 0.1
_MAX_RESULT = 2_000


@dataclass(frozen=True)
class RunEvent:
    """Something that an agent did in a run.

    text        it wrote some more `text`
    discard     its last reply was cut off, by a crash or a lost connection, and is written
                again. Take away its `text`, which is what you got of it so far
    tool_start  the tool in `call` is about to run, or the agent in it got a task
    tool_end    that has a `result`, which is shortened if it is long. Calls that were
                rejected have this event only
    """

    type: Literal["text", "discard", "tool_start", "tool_end"]
    agent: str
    text: str = ""
    call: ToolCall | None = None
    result: str = ""


def run_events(workflow_id: str, *, client: DBOSClient | None = None) -> Iterator[RunEvent]:
    """What the agents of a run do, from its start until it ends. Waits for what is next.

        for event in run_events(run.workflow_id):
            if event.type == "text":
                print(event.text, end="", flush=True)

    It has the agents that stream: those from a config, and agent_step(..., stream=True).
    Agents that got a task from another one, or work at the same time, have runs of their own.

    client    a DBOSClient, to ask from a program that doesn't run the workflows
    """
    source: Any = client or DBOS
    if not source.list_workflows(workflow_ids=[workflow_id], load_input=False, load_output=False):
        raise ConfigError(f"there is no workflow {workflow_id!r}")
    reader = Reader()
    for entry in source.read_stream(workflow_id, STREAM, polling_interval_sec=_READ_EVERY):
        yield from reader.read(entry)


async def arun_events(
    workflow_id: str, *, client: DBOSClient | None = None
) -> AsyncIterator[RunEvent]:
    """The async version of run_events()."""
    source: Any = client or DBOS
    if not await source.list_workflows_async(
        workflow_ids=[workflow_id], load_input=False, load_output=False
    ):
        raise ConfigError(f"there is no workflow {workflow_id!r}")
    reader = Reader()
    async for entry in source.read_stream_async(
        workflow_id, STREAM, polling_interval_sec=_READ_EVERY
    ):
        for event in reader.read(entry):
            yield event


class Writer:
    """Puts what one try of an agent does into the stream. For use in a DBOS step."""

    def __init__(self, agent: str, conversation: str, messages: Sequence[Message]) -> None:
        self._base = {"agent": agent, "in": conversation}
        self._text = ""
        self._written = 0.0
        self._replies = _replies(messages)
        self._write(type="begin", replies=self._replies)
        # A program can stop after it saved a result, and before it wrote that here. The
        # reader skips what it has already.
        last = max((i for i, m in enumerate(messages) if m.role == "assistant"), default=-1)
        calls = {call.id: call for call in messages[last].tool_calls} if last >= 0 else {}
        for message in messages[last + 1 :]:
            if call := calls.get(message.tool_call_id or ""):
                self.call("tool_end", call, message.content)

    def event(self, event: ToolEvent) -> None:
        if event.type == "text":
            self._text += event.text
            if time.monotonic() - self._written >= _WRITE_EVERY:
                self._flush()
        elif event.type != "done" and event.call:
            self.call(event.type, event.call, to_text(event.result.output) if event.result else "")

    def call(self, type: str, call: ToolCall, result: str = "") -> None:
        self._flush()
        if len(result) > _MAX_RESULT:
            result = f"{result[:_MAX_RESULT]}..."
        shown = {"id": call.id, "name": call.name, "arguments": call.arguments}
        self._write(type=type, call=shown, result=result)

    def before_save(self) -> None:
        # A saved reply isn't written again, so all of it must be in the stream.
        self._flush()

    def after_save(self, messages: Sequence[Message]) -> None:
        if (replies := _replies(messages)) > self._replies:
            self._replies = replies
            self._write(type="saved")

    def _flush(self) -> None:
        if self._text:
            self._write(type="text", text=self._text)
            self._text = ""

    def _write(self, **entry: Any) -> None:
        # As text, so that programs in other languages can read it too.
        DBOS.write_stream(STREAM, json.dumps({**self._base, **entry}, default=str))
        self._written = time.monotonic()


@dataclass
class _Agent:
    """What the stream has of one agent so far."""

    text: str = ""
    """Of a reply that isn't saved yet."""
    replies: int | None = None
    seen: set[tuple[str, str]] = field(default_factory=set)
    """What has been said about which call."""


class Reader:
    """Turns the entries of a stream, from its first one, into events."""

    def __init__(self) -> None:
        self._agents: dict[str, _Agent] = {}

    def read(self, entry: str) -> list[RunEvent]:
        data = json.loads(entry)
        name, agent = data["agent"], self._agents.setdefault(data["in"], _Agent())
        match data["type"]:
            case "text":
                agent.text += data["text"]
                return [RunEvent("text", name, data["text"])]
            case "saved":
                agent.text = ""
                agent.replies = (agent.replies or 0) + 1
            case "begin":
                # If it stopped right after saving, the reply is whole, although it isn't
                # marked as saved.
                lost = agent.text if data["replies"] == agent.replies else ""
                agent.text, agent.replies = "", data["replies"]
                return [RunEvent("discard", name, lost)] if lost else []
            case "tool_start" | "tool_end" as type:
                call = ToolCall(**data["call"])
                if (type, call.id) in agent.seen:  # after a crash, some things come again
                    return []
                agent.seen.add((type, call.id))
                return [RunEvent(type, name, call=call, result=data["result"])]
        return []


def _replies(messages: Sequence[Message]) -> int:
    return sum(message.role == "assistant" for message in messages)
