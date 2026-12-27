import asyncio
import threading
import time

import pytest
from pydantic import BaseModel

from agentcrux import (
    ConfigError,
    LLMLayerConfig,
    MetricsLayerConfig,
    ToolBlocked,
    ToolCall,
    agent_tool,
    arun_tools,
    astream_tools,
    get_metrics_provider,
    run_tools,
    stream_tools,
    tool,
)
from agentcrux.config import Pricing
from agentcrux.errors import LLMRequestError
from agentcrux.llm import LLMResponse, MockLLMProvider


def call(name, id="1", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments)


def calls(*tool_calls):
    return LLMResponse(text="", stop_reason="tool_use", tool_calls=list(tool_calls))


def model(*replies, **options):
    return MockLLMProvider(replies=list(replies), **options)


@tool
def look_up(topic: str) -> str:
    """Look something up."""
    return f"facts about {topic}"


@tool(needs_approval=True)
def delete(path: str) -> str:
    """Delete a file."""
    return f"deleted {path}"


def deleter(name="cleaner", **options):
    llm = model(call("delete", path=name), "Cleaned")
    return agent_tool(name, "Deletes files.", llm=llm, tools=[delete], **options)


def run_sync(llm, tools, **options):
    return run_tools(llm, "Go", tools, **options)


def run_async(llm, tools, **options):
    return asyncio.run(arun_tools(llm, "Go", tools, **options))


both = pytest.mark.parametrize("run", [run_sync, run_async])


@both
def test_an_agent_does_a_task_for_another(run):
    helper = model(call("look_up", topic="Oslo"), "Oslo is cold")
    researcher = agent_tool(
        "researcher", "Finds facts.", llm=helper, tools=[look_up], system="Be brief."
    )
    lead = model(call("researcher", task="Tell me about Oslo"), "Pack a coat")
    result = run(lead, [researcher])
    assert result.text == "Pack a coat"
    assert result.messages[2].content == "Oslo is cold"
    first = helper.requests[0]
    assert (first.system, [m.content for m in first.messages]) == (
        "Be brief.",
        ["Tell me about Oslo"],
    )
    [offered] = lead.requests[0].tools
    assert offered.description == "Finds facts."
    assert "sees only this" in offered.input_schema["properties"]["task"]["description"]


def test_it_can_be_called_like_a_function():
    assert agent_tool("a", "Helps.", llm=model("Hello"))("Hi") == "Hello"
    with pytest.raises(ConfigError, match="approve"):
        deleter()("Hi")


def test_it_can_return_structured_output():
    class City(BaseModel):
        name: str

    helper = agent_tool("a", "Helps.", llm=model('{"name": "Oslo"}'), output_schema=City)
    result = run_tools(model(call("a", task="x"), "Done"), "Go", [helper])
    assert result.messages[2].content == '{"name":"Oslo"}'


@both
def test_agents_work_at_the_same_time(run):
    meet = threading.Barrier(2, timeout=10)

    @tool
    def wait_for_the_other() -> str:
        """Wait."""
        meet.wait()
        return "met"

    team = [
        agent_tool(
            n, "Helps.", llm=model(call("wait_for_the_other"), n), tools=[wait_for_the_other]
        )
        for n in ("a", "b")
    ]
    lead = model(calls(call("a", "1", task="x"), call("b", "2", task="x")), "Done")
    result = run(lead, team)
    assert [m.content for m in result.messages if m.role == "tool"] == ["a", "b"]


@both
def test_approval_is_passed_up_one_question_at_a_time(run):
    asking, seen = [], []

    def approve(call):
        asking.append(call)
        time.sleep(0.05)
        assert len(asking) == 1, "two questions at once"
        asking.pop()
        seen.append((call.agent, call.name))
        return call.agent == "a"

    lead = model(calls(*(call(n, n, task="x") for n in "abc")), "Done")
    result = run(lead, [deleter(n) for n in "abc"], approve=approve)
    assert sorted(seen) == [("a", "delete"), ("b", "delete"), ("c", "delete")]
    assert result.text == "Done"


def test_async_approval_is_asked_one_question_at_a_time():
    asking = 0

    async def approve(call):
        nonlocal asking
        asking += 1
        assert asking == 1, "two questions at once"
        await asyncio.sleep(0.02)
        asking -= 1
        return True

    lead = model(calls(call("a", "1", task="x"), call("b", "2", task="x")), "Done")
    result = run_async(lead, [deleter("a"), deleter("b")], approve=approve)
    assert [m.content for m in result.messages if m.role == "tool"] == ["Cleaned", "Cleaned"]


@both
def test_time_spent_on_approval_does_not_count(run):
    def approve(call):
        time.sleep(0.3)
        return True

    result = run(
        model(call("cleaner", task="x"), "Done"), [deleter()], approve=approve, timeout=0.1
    )
    assert result.messages[2].content == "Cleaned"


@both
def test_hooks_are_passed_down_unless_it_has_its_own(run):
    seen = []

    def before(call):
        seen.append((call.agent, call.name))
        if call.name == "look_up":
            raise ToolBlocked("not now")

    def helper(name, **options):
        llm = model(call("look_up", topic="x"), "Sorry")
        return agent_tool(name, "Helps.", llm=llm, tools=[look_up], **options), llm

    guarded, guarded_llm = helper("guarded")
    own, own_llm = helper("own", before=lambda call: None)
    lead = model(call("guarded", task="x"), call("own", task="x"), "Done")
    run(lead, [guarded, own], before=before)
    assert seen == [(None, "guarded"), ("guarded", "look_up"), (None, "own")]
    assert "blocked" in guarded_llm.requests[1].messages[-1].content
    assert own_llm.requests[1].messages[-1].content == "facts about x"


@both
def test_a_broken_hook_ends_the_main_run(run):
    def before(call):
        if call.agent:
            raise RuntimeError("the check is broken")

    inner = agent_tool("inner", "Helps.", llm=model(call("look_up", topic="x")), tools=[look_up])
    outer = agent_tool("outer", "Helps.", llm=model(call("inner", task="x")), tools=[inner])
    lead = model(call("outer", task="x"), "Done")
    with pytest.raises(RuntimeError, match="the check is broken"):
        run(lead, [outer], before=before)
    assert len(lead.requests) == 1


@both
@pytest.mark.parametrize("parallel", [True, False])
def test_a_missing_approve_ends_the_main_run(run, parallel):
    lead = model(call("cleaner", task="x"), "Done")
    with pytest.raises(ConfigError, match="pass `approve`: delete"):
        run(lead, [deleter()], parallel=parallel)


@both
def test_other_failures_are_told_to_the_main_agent(run):
    class Down(MockLLMProvider):
        def _complete(self, request):
            raise LLMRequestError("no such model")

    looping = model(*[call("look_up", topic="x")] * 3)
    team = [
        agent_tool("down", "Helps.", llm=Down()),
        agent_tool("looping", "Helps.", llm=looping, tools=[look_up], max_rounds=2),
    ]
    lead = model(calls(call("down", "1", task="x"), call("looping", "2", task="x")), "Done")
    result = run(lead, team)
    down, loop = [m for m in result.messages if m.role == "tool"]
    assert result.text == "Done"
    assert "no such model" in down.content and down.is_error
    assert "ToolRoundLimitError" in loop.content and loop.is_error


@both
def test_cost_and_tokens_include_every_agent(run):
    config = LLMLayerConfig(provider="mock", pricing=Pricing(input=1_000_000, output=0))

    def priced(*replies):
        return MockLLMProvider(config, replies=list(replies))

    inner = agent_tool("inner", "Helps.", llm=priced("ok"))
    failing = agent_tool("failing", "Helps.", llm=priced(call("look_up", topic="x")), max_rounds=1)
    outer_llm = priced(call("inner", task="one two"), "ok")
    outer = agent_tool("outer", "Helps.", llm=outer_llm, tools=[inner])
    lead = priced(call("outer", task="one"), call("failing", task="one"), "Done")
    alone = run(priced(call("look_up", topic="x"), "Done"), [look_up])
    result = run(lead, [outer, failing])
    assert result.rounds == 3
    assert result.cost == result.usage.input_tokens
    assert result.usage.input_tokens > alone.usage.input_tokens
    spent = [r for llm in (lead, outer_llm, inner._llm, failing._llm) for r in llm.requests]
    assert len(spent) == 7


@both
def test_telemetry_says_which_agent(run):
    metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
    llm = model(call("look_up", topic="x"), "ok", metrics=metrics)
    inner = agent_tool("inner", "Helps.", llm=llm, tools=[look_up])
    outer = agent_tool(
        "outer", "Helps.", llm=model(call("inner", task="x"), "ok", metrics=metrics), tools=[inner]
    )
    run(model(call("outer", task="x"), "Done", metrics=metrics), [outer], metrics=metrics)
    counters = metrics.snapshot()["counters"]
    assert counters["tool.calls{agent=outer/inner,status=ok,tool=look_up}"] == 1
    assert counters["tool.calls{status=ok,tool=outer}"] == 1
    assert counters["llm.calls{agent=outer/inner,model=mock,provider=mock,status=ok}"] == 2
    assert counters["llm.calls{model=mock,provider=mock,status=ok}"] == 2


def test_the_calling_agent_is_not_saved():
    seen = []
    lead = model(call("cleaner", task="x"), "Done")
    run_tools(lead, "Go", [deleter()], approve=lambda call: seen.append(call) or True)
    assert seen[0].agent == "cleaner"
    assert "agent" not in seen[0].model_dump()


def test_streaming_shows_the_main_agent():
    def team():
        helper = agent_tool("a", "Helps.", llm=model("secret"))
        return model(call("a", task="x"), "Done"), "Go", [helper]

    async def collect():
        return [event async for event in astream_tools(*team())]

    for events in (list(stream_tools(*team())), asyncio.run(collect())):
        assert [e.type for e in events] == ["tool_start", "tool_end", "text", "done"]


def test_cancelling_the_main_agent_stops_the_others():
    log = []

    @tool
    async def slow() -> str:
        """Wait."""
        log.append("started")
        try:
            await asyncio.sleep(30)
        finally:
            log.append("stopped")
        return "never"

    helper = agent_tool("a", "Helps.", llm=model(call("slow"), "ok"), tools=[slow])

    async def main():
        task = asyncio.create_task(arun_tools(model(call("a", task="x")), "Go", [helper]))
        while not log:
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.wait({task})
        await asyncio.sleep(0.05)

    asyncio.run(main())
    assert log == ["started", "stopped"]


def test_wrong_options_are_reported_at_once():
    with pytest.raises(TypeError):
        agent_tool("a", "Helps.", llm=model(), aprove=print)
    with pytest.raises(ConfigError, match="max_rounds"):
        agent_tool("a", "Helps.", llm=model(), max_rounds=0)
    with pytest.raises(ConfigError, match="tool name"):
        agent_tool("my agent", "Helps.", llm=model())
