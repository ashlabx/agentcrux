import asyncio
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentcrux import (
    ConfigError,
    ToolCall,
    ToolConnectionError,
    ToolsLayerConfig,
    arun_tools,
    get_tool_provider,
    run_tools,
)
from agentcrux.llm import MockLLMProvider
from agentcrux.tools import InvalidArguments
from agentcrux.tools.mcp_provider import McpToolProvider

COMMAND = [sys.executable, str(Path(__file__).with_name("mcp_server.py"))]


@pytest.fixture(scope="module")
def url():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen([*COMMAND, str(port)], stderr=subprocess.DEVNULL)
    for _ in range(200):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                break
        time.sleep(0.1)
    yield f"http://127.0.0.1:{port}/mcp"
    process.kill()
    process.wait()


@pytest.fixture(params=["stdio", "http"])
def where(request):
    if request.param == "stdio":
        return {"command": COMMAND}
    return {"url": request.getfixturevalue("url")}


def call(name, id="1", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments)


def script(*replies):
    return MockLLMProvider(replies=replies)


def connection_threads():
    return [t for t in threading.enumerate() if t.name == "agentcrux-mcp"]


def test_tools_are_listed_and_called(where):
    with McpToolProvider(**where) as tools:
        listed = {tool.name: tool for tool in tools.list_tools()}
        assert listed["add"].description == "Add two numbers."
        assert set(listed["add"].input_schema["properties"]) == {"a", "b"}
        assert tools.call_tool("add", {"a": 1, "b": 2}).output == "3"
        failed = tools.call_tool("broken", {})
        assert failed.error == "failed" and "broken" in failed.output
        assert tools.call_tool("nope", {}).error == "unknown_tool"
        picture = tools.call_tool("picture", {}).output
        assert picture == "A cat\n[image not shown: image/png]"
    assert connection_threads() == []


def test_async_use_from_two_event_loops(where):
    async def add(tools, a):
        await tools.alist_tools()
        calls = [tools.acall_tool("add", {"a": a, "b": b}) for b in range(5)]
        return [result.output for result in await asyncio.gather(*calls)]

    with McpToolProvider(**where) as tools:
        assert asyncio.run(add(tools, 0)) == ["0", "1", "2", "3", "4"]
        assert asyncio.run(add(tools, 10)) == ["10", "11", "12", "13", "14"]


def test_with_a_model(where):
    calls = [call("calc_add", a=1, b=2), call("calc_add", id="2", a="x", b=2)]
    with McpToolProvider(**where, prefix="calc_", trusted=["add"], only=["add"]) as tools:
        outcome = run_tools(script(calls, "ok"), "Go", tools)
    good, bad = [m for m in outcome.messages if m.role == "tool"]
    assert (good.content, good.is_error) == ("3", False)
    assert bad.is_error and bad.content.startswith("a: ")


def test_with_a_model_async():
    async def main():
        async with McpToolProvider(command=COMMAND) as tools:
            return await arun_tools(
                script(call("add", a=1, b=2), "ok"), "Go", tools, approve=lambda call: True
            )

    assert asyncio.run(main()).messages[2].content == "3"
    assert connection_threads() == []


def test_untrusted_tools_need_approval():
    llm = script("ok")
    with McpToolProvider(command=COMMAND, trusted=["add"]) as tools:
        with pytest.raises(ConfigError, match="broken") as error:
            run_tools(llm, "Go", tools)
        assert "add" not in str(error.value) and llm.requests == []
        assert tools.needs_approval("unheard_of")


def test_unusual_names_are_adjusted():
    with McpToolProvider(command=COMMAND, only=["files/read.text"], env={"X": "1"}) as tools:
        assert [tool.name for tool in tools.list_tools()] == ["files_read_text"]
        assert tools.call_tool("files_read_text", {"name": "X"}).output == "1"


def test_the_server_does_not_see_other_variables(monkeypatch):
    monkeypatch.setenv("MY_SECRET", "hush")
    with McpToolProvider(command=COMMAND) as tools:
        tools.list_tools()
        assert tools.call_tool("files_read_text", {"name": "MY_SECRET"}).output == "not set"


def test_headers_are_sent(server):
    server.replies.append((401, {}, b"{}"))
    tools = McpToolProvider(url=server.url, headers={"Authorization": "Bearer t"})
    with pytest.raises(ToolConnectionError):
        tools.list_tools()
    tools.close()
    assert "Bearer t" in str(server.requests[0])


def test_a_crashed_server_is_restarted_but_the_call_is_not_repeated():
    calls = [call("crash")], [call("add", a=1, b=2)]
    with McpToolProvider(command=COMMAND, trusted=["crash", "add"], only=["crash", "add"]) as tools:
        outcome = run_tools(script(*calls, "ok"), "Go", tools, timeout=20)
    crashed, added = [m for m in outcome.messages if m.role == "tool"]
    assert crashed.is_error and "lost the connection" in crashed.content
    assert added.content == "3"


def test_a_slow_tool_times_out(where):
    with McpToolProvider(**where, trusted=["slow"], only=["slow"]) as tools:
        tools.list_tools()  # connects, which can take a while
        start = time.perf_counter()
        outcome = run_tools(script(call("slow"), "ok"), "Go", tools, timeout=0.3)
        assert time.perf_counter() - start < 2.5
        assert "Timed out" in outcome.messages[2].content


@pytest.mark.parametrize(
    "where",
    [
        {"command": ["no-such-program-here"]},
        {"command": [sys.executable, "-c", "pass"]},
        {"url": "http://127.0.0.1:9/mcp"},
    ],
)
def test_connection_failures_are_clear_and_leave_nothing_running(where):
    tools = McpToolProvider(**where)
    for _ in range(2):
        with pytest.raises(ToolConnectionError, match="couldn't connect"):
            tools.list_tools()
    tools.close()
    assert connection_threads() == []


def test_a_server_that_never_answers():
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    tools = McpToolProvider(command=command, connect_timeout=0.5)
    with pytest.raises(ToolConnectionError, match="too long"):
        tools.list_tools()
    tools.close()


def test_a_program_can_end_without_closing():
    code = (
        "import sys; from agentcrux.tools.mcp_provider import McpToolProvider\n"
        "t = McpToolProvider(command=sys.argv[1:]); print(len(t.list_tools()))"
    )
    command = [sys.executable, "-c", code, *COMMAND]
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.stdout.strip() == "6" and "Traceback" not in result.stderr


def test_every_page_of_tools_is_read():
    class Paged:
        async def list_tools(self, *, cursor, cache_mode):
            number = int(cursor or 0)
            tool = SimpleNamespace(name=f"t{number}", description="x", input_schema={})
            return SimpleNamespace(
                tools=[tool], next_cursor=str(number + 1) if number < 2 else None
            )

    tools = asyncio.run(McpToolProvider(command=["x"])._list(Paged()))
    assert [tool.name for tool in tools] == ["t0", "t1", "t2"]


def test_a_schema_cannot_make_us_fetch_urls(server):
    tools = McpToolProvider(command=["x"])
    schema = {"type": "object", "properties": {"a": {"$ref": f"{server.url}/schema"}}}
    tools._tools = {"x": SimpleNamespace(name="x", input_schema=schema)}
    assert tools.check_arguments("x", {"a": 1}) == {"a": 1}
    assert server.requests == []
    tools._tools["x"].input_schema = {"type": "object", "required": ["b"]}
    with pytest.raises(InvalidArguments, match="'b' is a required property"):
        tools.check_arguments("x", {})


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"command": ["x"], "url": "http://x"},
        {"command": "npx server"},
        {"command": []},
        {"command": ["x"], "trusted": "add"},
        {"command": ["x"], "headers": {"a": "b"}},
        {"url": "http://x", "env": {"a": "b"}},
        {"command": ["x"], "unknown": 1},
    ],
)
def test_bad_settings(options):
    with pytest.raises(ConfigError):
        get_tool_provider(ToolsLayerConfig(provider="mcp", extra=options))


def test_misspelled_tool_names_are_reported():
    config = ToolsLayerConfig(provider="mcp", extra={"command": COMMAND, "trusted": ["ad"]})
    with get_tool_provider(config) as tools:
        with pytest.raises(ConfigError, match="no tools named: ad"):
            tools.list_tools()


class Failing:
    """A client that can't connect, and finds out at once."""

    async def __aenter__(self):
        raise OSError("no such server")

    async def __aexit__(self, *exc_info): ...


def test_an_instant_failure_reaches_every_waiting_request(monkeypatch):
    tools = McpToolProvider(command=["x"])
    monkeypatch.setattr(tools, "_open_client", Failing)

    async def main():
        requests = [tools.alist_tools() for _ in range(10)]
        async with asyncio.timeout(20):
            return await asyncio.gather(*requests, return_exceptions=True)

    for _ in range(50):
        for error in asyncio.run(main()):
            assert isinstance(error, ToolConnectionError) and "no such server" in str(error)


def test_closing_during_a_request_ends_it():
    with McpToolProvider(command=COMMAND, only=["slow"]) as tools:
        tools.list_tools()

        async def main():
            running = asyncio.create_task(tools.acall_tool("slow", {}))
            await asyncio.sleep(0.3)
            await asyncio.to_thread(tools.close)
            async with asyncio.timeout(5):
                await running

        with pytest.raises(ToolConnectionError):
            asyncio.run(main())


def test_closing_while_connecting_does_not_wait():
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    tools = McpToolProvider(command=command)

    async def main():
        running = asyncio.create_task(tools.alist_tools())
        await asyncio.sleep(0.3)
        await asyncio.to_thread(tools.close)
        await running

    start = time.perf_counter()
    with pytest.raises(ToolConnectionError, match="closed"):
        asyncio.run(main())
    assert time.perf_counter() - start < 8
