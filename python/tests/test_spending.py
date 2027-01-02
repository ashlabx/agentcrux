"""Spending limits, for single models and for whole programs."""

import asyncio
import pickle
import sqlite3
import subprocess
import sys
import time

import pytest
from dbos import DBOS

from agentcrux import (
    LATER,
    RUN_AGAIN,
    ConfigError,
    CostLimitError,
    Edit,
    LLMLayerConfig,
    LLMOutputError,
    Pricing,
    Reject,
    Respond,
    SpendingLimit,
    ToolCall,
    agent_tool,
    arun_tools,
    run_tools,
    workflows,
)
from agentcrux.app import App
from agentcrux.cli.chat import _ask
from agentcrux.llm import (
    FallbackLLMProvider,
    HookedLLMProvider,
    LLMResponse,
    MockLLMProvider,
    Usage,
)
from agentcrux.workflows import open_questions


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


ANSWERED = []


def answer(question, decision):
    """It stays open for a moment, until the workflow has read the answer."""
    workflows.answer(question, decision)
    ANSWERED.append(question)


def question(limit=None, count=1):
    for _ in range(100):
        found = [q for q in open_questions() if q.limit == limit and q not in ANSWERED]
        if len(found) == count:
            return found[0]
        time.sleep(0.1)
    raise AssertionError("nobody asked")


def ended(run):
    """Whether it ended well. A test has to end its runs, or Python waits for them."""
    try:
        return run.get_result() == "one two three"
    except CostLimitError:
        return False


def start(agent):
    return DBOS.start_workflow(agent.workflow, "Go")


def test_it_asks_and_goes_on_where_it_was(make):
    with make("max_cost = 2") as app:
        run = start(app.agents.clerk)
        answer(question(), True)  # it has cost 2 by now, one for each call of a tool
        asked = question("task")
        assert asked.asker == "clerk"
        assert asked.call.arguments == {"spent": 2, "limit": 2, "per": "task"}
        for wrong in (Respond("yes"), RUN_AGAIN, Edit({})):
            with pytest.raises(ConfigError, match="spending limit"):
                answer(asked, wrong)
        answer(asked, True)
        assert run.get_result() == "one two three"
        with sqlite3.connect("spending.db") as db:  # nothing was paid for twice
            assert db.execute("SELECT cost FROM spending").fetchall() == [(1,), (1,), (3,)]
        db.close()
        # Another task has a limit of its own.
        other = start(app.agents.clerk)
        answer(question(), False)
        answer(question("task"), Reject("too much"))
        with pytest.raises(CostLimitError, match="this task has cost 2. The limit is max_cost = 2"):
            other.get_result()


@pytest.mark.parametrize("go_on", [True, False])
def test_the_agents_that_it_asks_count_too(make, go_on):
    """And a no is for all of them, so the one that gave out the work doesn't ask again."""
    with make("max_cost = 3") as app:
        run = start(app.agents.boss)
        answer(question(), True)
        asked = question("task")
        assert asked.asker == "clerk" and asked.workflow_id != run.workflow_id
        answer(asked, go_on)
        if go_on:  # as much again is 6, which the clerk's answer uses up
            answer(question("task"), True)
            assert run.get_result() == "done"
        else:
            with pytest.raises(CostLimitError, match="this task has cost 3"):
                run.get_result()
    with sqlite3.connect("spending.db") as db:
        assert db.execute("SELECT DISTINCT task FROM spending").fetchall() == [(run.workflow_id,)]
    db.close()


FIRST_PROGRAM = """
import os, time
from dbos import DBOS
from agentcrux.app import App
from agentcrux.workflows import open_questions

app = App.from_config()
app.start()
DBOS.start_workflow(app.agents.clerk.workflow, "Go")
while not open_questions():
    time.sleep(0.1)
os._exit(0)
"""


def test_it_goes_on_waiting_after_a_restart(make):
    app = make("max_cost = 1")
    subprocess.run([sys.executable, "-c", FIRST_PROGRAM], check=True, timeout=60)
    with app:
        asked = question("task")
        answer(asked, True)
        answer(question(), False)  # it went on to the next tool
        answer(question("task"), False)
        with pytest.raises(CostLimitError):
            DBOS.retrieve_workflow(asked.workflow_id).get_result()


def test_the_day_counts_across_tasks_and_restarts(make):
    with make("max_cost_per_day = 4") as app:
        run = start(app.agents.clerk)
        answer(question(), True)
        assert run.get_result() == "one two three"  # it costs 5 in all
    with make("max_cost_per_day = 4") as app:
        # Outside a workflow, nobody can be asked.
        with pytest.raises(CostLimitError, match="has cost 5 today. The limit is max_cost_per_day"):
            app.find_llm("looper").complete("Go")
        runs = [start(app.agents.clerk), start(app.agents.clerk)]
        answer(question("day", count=2), True)
        question()  # the first goes on, and the other is still asked about
        with sqlite3.connect("spending.db") as db:  # until the next day
            assert db.execute("SELECT max_cost FROM raised").fetchall() == [(9,)]
            db.execute("UPDATE spending SET at = at - 86400")
            db.execute("DELETE FROM raised")
        answer(question("day"), True)
        question(count=2)
        assert db.execute("SELECT * FROM raised").fetchall() == []  # the new day has its own limit
        db.close()
        answer(question(count=2), False)
        answer(question(), False)
        answer(question("day"), False)  # the second one, as the first has used up this day too
        assert sum(ended(run) for run in runs) == 1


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


@pytest.mark.parametrize(
    ("per", "shown"), [("task", "clerk has spent 0.5012 on this task"), ("day", "0.5012 today")]
)
def test_what_the_chat_asks(monkeypatch, capsys, per, shown):
    call = ToolCall(id="limit", name="go_on_spending", arguments={"spent": 0.50123, "limit": 0.5})
    prompts = []
    for typed, decision in (("y", True), ("no", False), ("l", LATER)):
        monkeypatch.setattr("builtins.input", lambda ask, typed=typed: prompts.append(ask) or typed)
        assert _ask(workflows.Question("1", "w", "clerk", call, per)) is decision
        assert shown in capsys.readouterr().out and "another 0.5?" in prompts[-1]
