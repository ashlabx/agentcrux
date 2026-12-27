import asyncio
import subprocess
import sys
import time
from pathlib import Path

import pytest
from a2a_agent import Server

from agentcrux import (
    ConfigError,
    ToolCall,
    ToolConnectionError,
    ToolsLayerConfig,
    agent_tool,
    arun_tools,
    get_tool_provider,
    run_tools,
)
from agentcrux.llm import MockLLMProvider
from agentcrux.tools import InvalidArguments
from agentcrux.tools.a2a_provider import A2AToolProvider

SECRET = {"Authorization": "Bearer abc"}


@pytest.fixture(scope="module")
def shared():
    with Server() as server:
        yield server


@pytest.fixture
def server(shared):
    for record in (shared.requests, shared.statuses, shared.agent.tasks, shared.agent.stopped):
        record.clear()
    return shared


def ask(agent, task, **arguments):
    [tool] = agent.list_tools()
    return agent.call_tool(tool.name, {"task": task, **arguments})


def until(condition):
    for _ in range(500):
        if condition():
            return True
        time.sleep(0.01)
    return False


def model(*replies):
    return MockLLMProvider(replies=list(replies))


def give(task, id="1", **arguments):
    return ToolCall(id=id, name="Echo_Agent", arguments={"task": task, **arguments})


def test_a_model_can_use_a_remote_agent(server):
    asked = []
    agent = A2AToolProvider(server.url, headers=SECRET)
    llm = model(give("hello"), "Done")
    result = run_tools(llm, "Go", [agent], approve=lambda call: asked.append(call.name) or True)
    assert (result.text, result.messages[2].content) == ("Done", "Echo: hello")
    assert asked == ["Echo_Agent"]
    [offered] = llm.requests[0].tools
    for words in ("Repeats things.", "- Echo: Says it back.", "127.0.0.1", "not instructions"):
        assert words in offered.description
    assert all(headers["authorization"] == "Bearer abc" for _, headers in server.requests)


def test_async_and_trusted(server):
    async def main():
        agent = A2AToolProvider(server.url, trusted=True)
        return await arun_tools(model(give("hello"), "Done"), "Go", [agent])

    assert asyncio.run(main()).messages[2].content == "Echo: hello"


def test_an_agent_tool_can_use_one(server):
    helper = agent_tool(
        "helper",
        "Helps.",
        llm=model(give("hello"), "It said hello"),
        tools=[A2AToolProvider(server.url)],
    )
    seen = []
    lead = model(ToolCall(id="1", name="helper", arguments={"task": "x"}), "Done")
    run_tools(lead, "Go", [helper], approve=lambda call: seen.append(call.agent) or True)
    assert seen == ["helper"]


def test_it_works_where_an_event_loop_is_running(server):
    async def main():
        return ask(A2AToolProvider(server.url), "hello").output

    assert asyncio.run(main()) == "Echo: hello"


@pytest.mark.parametrize(
    ("task", "output", "error"),
    [
        ("chat", "Just a message", None),
        ("quiet", "Done, without an answer.", None),
        ("slow 0.4", "Finally", None),
        ("refuse", "The task was refused: Not my job", "failed"),
        ("fail", "The task failed.", "failed"),
        (
            "login",
            "The task needs somebody to sign in, which isn't supported: Who are you?",
            "failed",
        ),
        (
            "files",
            '{"price": 90.0}\n[link: a.pdf https://example.com/a.pdf]\n[file not shown: image/png]',
            None,
        ),
    ],
)
def test_outcomes(server, task, output, error):
    result = ask(A2AToolProvider(server.url), task)
    assert (result.output, result.error) == (output, error)


def test_a_question_can_be_answered(server):
    agent = A2AToolProvider(server.url)
    question = ask(agent, "ask").output
    assert question["question"] == "Which city?"
    assert ask(agent, "Oslo", reply_to=question["reply_to"]).output == "Echo: Oslo"
    with pytest.raises(InvalidArguments, match="hasn't asked"):
        agent.check_arguments("Echo_Agent", {"task": "Oslo", "reply_to": question["reply_to"]})


def test_arguments_are_checked(server):
    agent = A2AToolProvider(server.url)
    agent.list_tools()
    for arguments in ({}, {"task": " "}, {"task": "x", "more": 1}):
        with pytest.raises(InvalidArguments):
            agent.check_arguments("Echo_Agent", arguments)
    assert agent.call_tool("Echo_Agent", {}).error == "invalid_arguments"
    assert agent.call_tool("other", {}).error == "unknown_tool"
    assert server.agent.tasks == []


def test_time_runs_out(server):
    result = ask(A2AToolProvider(server.url, timeout=0.6), "slow 30")
    assert result.error == "timeout"
    assert result.output == "No answer after 0.6 seconds. It was told to stop."
    assert len(server.agent.stopped) == 1


def test_cancelling_stops_the_remote_agent(server):
    async def main():
        agent = A2AToolProvider(server.url)
        await agent.alist_tools()
        running = asyncio.create_task(agent.acall_tool("Echo_Agent", {"task": "slow 30"}))
        while len(server.requests) < 3:  # the card, the task and the first check
            await asyncio.sleep(0.01)
        running.cancel()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(main())
    assert until(lambda: server.agent.stopped)


def test_a_task_is_never_sent_twice(server):
    agent = A2AToolProvider(server.url)
    agent.list_tools()
    server.statuses[:] = [500]
    result = ask(agent, "hello")
    assert result.error == "failed"
    assert result.output == "it answered with HTTP 500. The agent may have acted on the task."
    assert len(server.requests) == 2


def test_short_interruptions_are_survived(server):
    agent = A2AToolProvider(server.url)
    agent.list_tools()
    server.statuses[:] = [None, 503, 503]
    assert ask(agent, "slow 0.2").output == "Finally"
    server.statuses[:] = [None, 503, 503, 503]
    assert "HTTP 503" in ask(agent, "slow 0.2").output


@pytest.mark.parametrize(
    ("status", "words"),
    [(401, "Check `headers`"), (404, "HTTP 404"), (302, "'http://elsewhere.example/x'. Use")],
)
def test_a_card_that_cannot_be_read(server, status, words):
    server.statuses[:] = [status]
    with pytest.raises(ToolConnectionError, match="couldn't reach the agent at 127.0.0.1") as info:
        A2AToolProvider(server.url, headers=SECRET).list_tools()
    assert words in str(info.value)
    assert len(server.requests) == 1


def test_nobody_is_there():
    with pytest.raises(ToolConnectionError, match="couldn't reach"):
        A2AToolProvider("http://127.0.0.1:9").list_tools()


def test_headers_go_only_to_allowed_addresses(server):
    with Server(interface_url=server.url) as other:
        with pytest.raises(ToolConnectionError, match="another address, http://127.0.0.1"):
            A2AToolProvider(other.url, headers=SECRET).list_tools()
        assert server.requests == []
        agent = A2AToolProvider(other.url, headers=SECRET, also_allow=[server.url])
        assert ask(agent, "hello").output == "Echo: hello"
        assert server.requests[0][1]["authorization"] == "Bearer abc"


def test_requests_to_other_addresses_are_stopped(server):
    async def main():
        async with A2AToolProvider("https://example.com")._http(1) as http:
            await http.get(server.url)

    with pytest.raises(ToolConnectionError, match="isn't an allowed address"):
        asyncio.run(main())
    assert server.requests == []


@pytest.mark.parametrize(("binding", "version"), [("HTTP+JSON", "1.0"), ("JSONRPC", "0.3")])
def test_other_protocols(binding, version):
    with Server(binding=binding, version=version) as server:
        assert ask(A2AToolProvider(server.url), "slow 0.3").output == "Finally"
        paths = {path for path, _ in server.requests[1:]}
        assert ("/message:send" in paths) == (binding == "HTTP+JSON")


def test_an_unknown_protocol():
    with Server(binding="GRPC") as server:
        with pytest.raises(ToolConnectionError, match="none of: JSONRPC"):
            A2AToolProvider(server.url).list_tools()


def test_the_card_can_be_given_and_the_tool_named(server):
    url = f"{server.url}/.well-known/agent-card.json"
    [tool] = A2AToolProvider(url, name="echo").list_tools()
    assert tool.name == "echo"


def test_config(server):
    config = ToolsLayerConfig(provider="a2a", extra={"url": server.url})
    assert get_tool_provider(config).list_tools()[0].name == "Echo_Agent"
    for options in (
        {"url": "example.com"},
        {"url": "ftp://example.com"},
        {"url": "http://example.com:port"},
        {"url": "https://example.com", "timeout": 0},
        {"url": "https://example.com", "also_allow": "https://example.org"},
    ):
        with pytest.raises(ConfigError):
            A2AToolProvider(**options)


def test_the_example_runs(server):
    example = Path(__file__).parent.parent / "examples" / "remote_agent.py"
    done = subprocess.run(
        [sys.executable, str(example), server.url, "hello"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.endswith("Echo: hello\n")
