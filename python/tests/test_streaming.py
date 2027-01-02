"""Showing what a run does while it works. Some of these really kill the program."""

# ruff: noqa: F811  (a fixture has the name of its import)

import asyncio
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from dbos import DBOS
from pydantic import BaseModel
from starlette.testclient import TestClient
from test_workflows import call, chats, paid, pay, script, start, url, wait_for_questions  # noqa: F401

from agentcrux import ConfigError, LLMUnavailableError, Reject, ToolCall, agent_tool, tool
from agentcrux.app import App
from agentcrux.app.loading import load_module
from agentcrux.llm import StreamEvent
from agentcrux.workflows import DBOSClient, agent_step, answer, arun_events, run_events, streaming
from agentcrux.workflows.steps import WorkflowTool

APP = Path(__file__).with_name("streaming_app.py")
EXAMPLE = Path(__file__).parent.parent / "examples" / "web_chat"


class Answer(BaseModel):
    amount: int


@pytest.fixture(autouse=True)
def whole_replies(monkeypatch):
    """On a slow computer, a reply would be written in several pieces."""
    monkeypatch.setattr(streaming, "_WRITE_EVERY", 60)


def seen(events):
    return [(e.type, e.text) if e.call is None else (e.type, e.call.name, e.result) for e in events]


def test_text_and_tools(start, chats, pay, paid):
    llm = script([call()], "It is paid.")
    run = start(lambda: agent_step(llm, "Pay", [pay], chats=chats, name="clerk", stream=True).text)
    (question,) = wait_for_questions()
    answer(question, True)
    events = list(run_events("w"))
    assert seen(events) == [
        ("tool_start", "pay", ""),
        ("tool_end", "pay", "paid 5"),
        ("text", "It is paid."),
    ]
    assert {event.agent for event in events} == {"clerk"}
    assert events[0].call.arguments == {"amount": 5}
    assert run.get_result() == "It is paid." and paid == [5]
    assert list(run_events("w")) == events  # they stay


def test_a_call_that_is_rejected_only_ends(start, chats, pay):
    start(lambda: agent_step(script([call()], "Ok."), "Pay", [pay], chats=chats, stream=True).text)
    (question,) = wait_for_questions()
    answer(question, Reject("Too much"))
    first, last = seen(run_events("w"))
    assert first[:2] == ("tool_end", "pay") and "Too much" in first[2]
    assert last == ("text", "Ok.")


def test_nothing_without_asking_for_it(start, chats):
    run = start(lambda: agent_step(script("Hi."), "Hi", [], chats=chats).text)
    assert list(run_events("w")) == []
    assert run.get_result() == "Hi."


def test_data_has_no_text(start, chats):
    run = start(
        lambda: (
            agent_step(
                script('{"amount": 5}'), "?", [], chats=chats, output_schema=Answer, stream=True
            ).output.amount
        )
    )
    assert list(run_events("w")) == [] and run.get_result() == 5


def test_a_long_result_is_shortened(start, chats):
    @tool
    def look() -> str:
        """Look."""
        return "x" * 5000

    llm = script([ToolCall(id="1", name="look", arguments={})], "Done.")
    start(lambda: agent_step(llm, "Look", [look], chats=chats, stream=True).text)
    assert seen(run_events("w"))[1] == ("tool_end", "look", "x" * 2000 + "...")


def test_a_task_for_another_agent(start, chats):
    def helper(task):
        return agent_step(script("Oslo."), task, [], chats=chats, name="helper", stream=True).text

    made = WorkflowTool(DBOS.workflow(name="helper")(helper), name="helper", description="Helps")
    llm = script([ToolCall(id="1", name="helper", arguments={"task": "Where?"})], "In Oslo.")
    start(lambda: agent_step(llm, "Where?", [made], chats=chats, stream=True).text)
    assert seen(run_events("w")) == [
        ("tool_start", "helper", ""),
        ("tool_end", "helper", "Oslo."),
        ("text", "In Oslo."),
    ]


def test_an_agent_tool_is_one_tool(start, chats):
    helper = agent_tool("helper", "Helps.", llm=script("Oslo."))
    llm = script([ToolCall(id="1", name="helper", arguments={"task": "Where?"})], "In Oslo.")
    start(lambda: agent_step(llm, "Where?", [helper], chats=chats, stream=True).text)
    assert [event.type for event in run_events("w")] == ["tool_start", "tool_end", "text"]


def test_a_lost_connection(start, chats, monkeypatch):
    """The step tries again by itself, and the reader is told what to forget."""
    monkeypatch.setattr(streaming, "_WRITE_EVERY", 0)
    llm = script("The whole answer.")
    whole, tries = llm._stream, []

    def stream(request):
        tries.append(1)
        if len(tries) == 1:
            yield StreamEvent(text="The who")
            raise LLMUnavailableError("lost")
        yield from whole(request)

    llm._stream = stream
    start(lambda: agent_step(llm, "?", [], chats=chats, stream=True).text)
    first, lost, *rest = seen(run_events("w"))
    assert first == ("text", "The who") and lost == ("discard", "The who")
    assert "".join(text for _, text in rest) == "The whole answer."


def shown(events):
    """What somebody has on the screen in the end, if they follow the events."""
    text = ""
    for event in events:
        if event["type"] == "text":
            text += event["text"]
        elif event["type"] == "discard":
            assert event["text"] and text.endswith(event["text"])
            text = text.removesuffix(event["text"])
    return text


def test_being_killed_anywhere_shows_each_text_once(tmp_path):
    def run(folder, *kill_at):
        command = [sys.executable, str(APP), str(folder), *map(str, kill_at)]
        return subprocess.run(command, capture_output=True, text=True, timeout=120)

    def kill_and_restart(point):
        folder = tmp_path / str(point)
        folder.mkdir()
        killed = run(folder, point).returncode == 9
        after = run(folder)
        assert after.returncode == 0, after.stderr
        return killed, json.loads(after.stdout)

    with ThreadPoolExecutor(4) as pool:
        outcomes = list(pool.map(kill_and_restart, range(1, 25)))
    assert [killed for killed, _ in outcomes] == [True] * 23 + [False]  # so that's all points
    for point, (_, events) in enumerate(outcomes, 1):
        types = [event["type"] for event in events]
        assert shown(events) == "Let me look. It is there, as you said.", (point, events)
        assert types.count("tool_start") == types.count("tool_end") == 1, (point, events)


def test_a_run_that_does_not_exist(start):
    with pytest.raises(ConfigError, match="no workflow 'nope'"):
        list(run_events("nope"))

    async def read():
        return [event async for event in arun_events("nope")]

    with pytest.raises(ConfigError, match="no workflow 'nope'"):
        asyncio.run(read())


def test_another_program_can_read_it(start, chats, url):
    run = start(lambda: agent_step(script("Hello there."), "Hi", [], chats=chats, stream=True).text)
    run.get_result()
    client = DBOSClient(system_database_url=url)

    async def read():
        return [event async for event in arun_events("w", client=client)]

    try:
        assert seen(run_events("w", client=client)) == [("text", "Hello there.")]
        assert seen(asyncio.run(read())) == [("text", "Hello there.")]
    finally:
        client.destroy()


def test_the_web_page_example(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    for name in ("agentcrux.toml", "tools.py", "server.py"):
        text = (EXAMPLE / name).read_text(encoding="utf-8")
        if name == "agentcrux.toml":  # something may listen for traces on this computer
            text += '\n[observability]\nprovider = "noop"\n'
        (tmp_path / name).write_text(text, encoding="utf-8")
    app = App.from_config(tmp_path / "agentcrux.toml")
    server = load_module("server", tmp_path)
    order = ToolCall(id="1", name="find_order", arguments={"order": 42})
    app.agents["support"].llm = script([order], "A lamp.", RuntimeError("broken"))
    try:
        with app, TestClient(server.make_server(app), base_url="http://localhost") as web:
            assert "EventSource" in web.get("/").text

            def ask():
                run = web.post("/runs", json={"text": "What is order 42?"}).json()["id"]
                reply = web.get(f"/runs/{run}")
                assert reply.headers["content-type"].startswith("text/event-stream")
                return [json.loads(line[6:]) for line in reply.text.splitlines() if line]

            events = ask()
            assert [event["type"] for event in events] == ["tool_start", "tool_end", "text", "done"]
            assert events[0]["tool"] == "find_order" and events[2]["text"] == "A lamp."
            assert [event["type"] for event in ask()] == ["failed"]
            # Neither another site nor another name for this computer gets in.
            assert web.post("/runs", content='{"text": "x"}').status_code == 415
            assert web.get("/", headers={"host": "evil.example"}).status_code == 400
    finally:
        DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)
        for name in ("tools", "server"):
            sys.modules.pop(name, None)
