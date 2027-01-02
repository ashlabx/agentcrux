"""Spending limits, for single models and for whole programs."""

import asyncio
import pickle
import sqlite3
import sys
import time

import pytest
from dbos import DBOS

from agentcrux import (
    ConfigError,
    CostLimitError,
    LLMLayerConfig,
    LLMOutputError,
    Pricing,
    SpendingLimit,
    ToolCall,
    agent_tool,
    arun_tools,
    run_tools,
)
from agentcrux.app import App
from agentcrux.llm import (
    FallbackLLMProvider,
    HookedLLMProvider,
    LLMResponse,
    MockLLMProvider,
    Usage,
)
from agentcrux.workflows import answer, open_questions


def reply(cost, text="", tool=None, **arguments):
    """A reply that costs this much with model()."""
    calls = []
    if tool:
        calls = [ToolCall(id=f"{tool}-{time.time_ns()}", name=tool, arguments=arguments)]
    return LLMResponse(
        text=text,
        stop_reason="tool_use" if tool else "stop",
        tool_calls=calls,
        usage=Usage(input_tokens=0, output_tokens=cost),
    )


def model(*replies, price=1_000_000):
    pricing = None if price is None else Pricing(input=price, output=price)
    return MockLLMProvider(LLMLayerConfig(provider="mock", pricing=pricing), replies=replies)


def look() -> str:
    """Look."""
    return "seen"


def test_it_stops_before_the_next_call():
    plain = model(reply(2, tool="look"), reply(2, tool="look"), reply(1, "never"))
    limit = SpendingLimit(3)
    saved = []
    with pytest.raises(CostLimitError, match="has cost 4, and the limit is 3") as caught:
        run_tools(limit.watch(plain), "Go", [look], save=saved.append)
    assert limit.spent == 4 and len(plain.requests) == 2
    assert str(pickle.loads(pickle.dumps(caught.value))) == str(caught.value)
    # Nothing is half done, so it can go on with a higher limit.
    assert saved[-1][-1].content == "seen"
    assert run_tools(SpendingLimit(9).watch(plain), saved[-1], [look]).text == "never"


def test_the_last_answer_counts_even_if_it_goes_over():
    llm = SpendingLimit(1).watch(model(reply(5, "here")))
    assert llm.complete("Go").text == "here"
    with pytest.raises(CostLimitError):
        llm.complete("More")


def test_streams_and_async():
    async def go(llm):
        return (await arun_tools(llm, "Go", [look])).text

    limit = SpendingLimit(2)
    llm = limit.watch(model(reply(1, "one"), reply(1, "two")))
    assert "".join(event.text for event in llm.stream("Go")) == "one"
    assert asyncio.run(go(llm)) == "two" and limit.spent == 2
    with pytest.raises(CostLimitError):
        list(llm.stream("Go"))
    with pytest.raises(CostLimitError):
        asyncio.run(go(llm))


def test_agents_can_share_a_limit():
    limit = SpendingLimit(3)
    helper = model(*(reply(2, tool="look") for _ in range(5)))
    boss = model(reply(1, tool="helper", task="a"), reply(1, "never"))
    tool = agent_tool("helper", "Helps.", llm=limit.watch(helper), tools=[look])
    with pytest.raises(CostLimitError):
        run_tools(limit.watch(boss), "Go", [tool])
    assert len(helper.requests) == 1 and len(boss.requests) == 1


def test_a_reply_that_does_not_fit_costs_money_too():
    limit = SpendingLimit(1)
    llm = limit.watch(model(reply(3, "not json")))
    with pytest.raises(LLMOutputError):
        llm.complete("Go", output_schema={"type": "object"})
    assert limit.spent == 3


def test_it_needs_prices():
    free, unpriced = model(price=0), model(price=None)
    assert SpendingLimit(1).watch(free).complete("Go").cost == 0
    for llm in (unpriced, HookedLLMProvider(unpriced), FallbackLLMProvider([free, unpriced])):
        with pytest.raises(ConfigError, match="`pricing` for mock"):
            SpendingLimit(1).watch(llm)
    unsure = HookedLLMProvider(unpriced)
    unsure.unpriced = list  # such as a provider of somebody else
    with pytest.raises(ConfigError, match="what each reply costs"):
        SpendingLimit(1).watch(unsure).complete("Go")
    for wrong in (0, -1, float("nan")):
        with pytest.raises(ConfigError, match="more than 0"):
            SpendingLimit(wrong)


CONFIG = """
name = "shop"
model = "looper"
{limit}

[models.looper]
provider = "mock"
pricing = {{input = 0, output = 1_000_000}}
extra.replies = [{{tool = "look"}}, {{tool = "pay"}}, "one two three"]

[models.chief]
provider = "mock"
pricing = {{input = 0, output = 1_000_000}}
extra.replies = [{{tool = "clerk", arguments = {{task = "look"}}}}, "done"]

[agents.clerk]
about = "Looks."
instructions = "Look."
tools = ["look", "pay"]
approval = ["pay"]

[agents.boss]
model = "chief"
instructions = "Ask the clerk."
agents = ["clerk"]

[observability]
provider = "noop"
"""
TOOLS = '''
def look() -> str:
    """Look."""
    return "seen"

def pay() -> str:
    """Pay."""
    return "paid"
'''


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)

    def app(limit):
        DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)
        (tmp_path / "agentcrux.toml").write_text(CONFIG.format(limit=limit), encoding="utf-8")
        (tmp_path / "tools.py").write_text(TOOLS, encoding="utf-8")
        return App.from_config()

    yield app
    sys.modules.pop("tools", None)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


def question():
    for _ in range(100):
        if found := open_questions():
            return found[0]
        time.sleep(0.1)
    raise AssertionError("nobody asked")


def test_a_pause_does_not_start_the_count_again(make):
    with make("max_cost = 2") as app:
        run = DBOS.start_workflow(app.agents.clerk.workflow, "Go")
        answer(question(), True)  # it has cost 2 by now, one for each call of a tool
        with pytest.raises(CostLimitError, match="this task has cost 2. The limit is max_cost = 2"):
            run.get_result()
        # Another task has a limit of its own.
        other = DBOS.start_workflow(app.agents.clerk.workflow, "Go")
        answer(question(), False)
        with pytest.raises(CostLimitError):
            other.get_result()


def test_the_agents_that_it_asks_count_too(make):
    with make("max_cost = 3") as app:
        run = DBOS.start_workflow(app.agents.boss.workflow, "Go")
        answer(question(), True)
        with pytest.raises(CostLimitError, match="this task has cost 3"):
            run.get_result()
    with sqlite3.connect("spending.db") as db:
        assert db.execute("SELECT DISTINCT task FROM spending").fetchall() == [(run.workflow_id,)]
    db.close()


def test_the_day_counts_across_tasks_and_restarts(make):
    with make("max_cost_per_day = 4") as app:
        run = DBOS.start_workflow(app.agents.clerk.workflow, "Go")
        answer(question(), True)
        assert run.get_result() == "one two three"  # it costs 5 in all
    app = make("max_cost_per_day = 4")
    with pytest.raises(CostLimitError, match="has cost 5 today. The limit is max_cost_per_day = 4"):
        app.find_llm("looper").complete("Go")
    with sqlite3.connect("spending.db") as db:
        db.execute("UPDATE spending SET at = at - 86400")
    db.close()
    assert app.find_llm("looper").complete("Go").tool_calls


def test_programs_need_prices_only_with_a_limit(make, tmp_path):
    make("")
    assert not (tmp_path / "spending.db").exists()
    make("")
    config = (tmp_path / "agentcrux.toml").read_text(encoding="utf-8")
    assert "max_cost" not in config
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)
    bare = "\n".join(line for line in config.splitlines() if not line.startswith("pricing"))
    (tmp_path / "agentcrux.toml").write_text(
        bare.replace('looper"\n', 'looper"\nmax_cost = 1\n', 1)
    )
    with pytest.raises(ConfigError, match="needs `pricing`"):
        App.from_config()
    with pytest.raises(ConfigError, match="max_cost"):
        make("max_cost = 0")
