"""agentcrux test. Above all, it must not run what may do harm."""

import json
import re
import shutil
import sys
import tomllib
from pathlib import Path

import pytest
from dbos import DBOS
from test_agent_config_docs import settings

from agentcrux import ConfigError, ToolCall
from agentcrux.app import App
from agentcrux.app.config import AppConfig
from agentcrux.app.testing import AgentTest, TestsConfig, run_tests
from agentcrux.cli import main
from agentcrux.llm import MockLLMProvider
from agentcrux.observability import NoopObservabilityProvider
from agentcrux.workflows import chat_messages

PAGE = Path(__file__).parent.parent.joinpath("docs/agent-tests.md").read_text(encoding="utf-8")
SERVER = [sys.executable, str(Path(__file__).with_name("mcp_server.py"))]
CONFIG = """
name = "shop"
model = "mock"
models.mock.provider = "mock"
observability.provider = "noop"

[agents.support]
instructions = "Help."
tools = ["refund", "send", "find", "handbook"]
agents = ["boss"]
approval = ["refund"]

[agents.boss]
about = "Decides"
instructions = "Decide."
tools = ["send", "find"]

[tools.handbook]
provider = "documents"
folder = "handbook"
"""
TOOLS = '''
from agentcrux import tool

def _done(name):
    with open("done.txt", "a") as file:
        file.write(name + " ")
    return name + " really ran"

def refund(order: int, amount: float) -> str:
    """Pay money back."""
    return _done("refund")

def send(text: str) -> str:
    """Send a mail."""
    return _done("send")

@tool(repeatable=True)
def find(order: int) -> str:
    """Look up an order."""
    return _done("find")

@tool(repeatable=True, needs_approval=True)
def peek(order: int) -> str:
    """Look at something private."""
    return _done("peek")
'''
REFUND = ToolCall(id="1", name="refund", arguments={"order": 42, "amount": 19.9})


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """Runs these tests with an agent that says these things."""
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools.py").write_text(TOOLS)
    (tmp_path / "agentcrux.toml").write_text(CONFIG)
    (tmp_path / "handbook").mkdir()
    (tmp_path / "handbook/refunds.md").write_text("Refunds take five days.")
    apps = []

    def shop(tests, replies=("ok",), more="", tools="", **options):
        config = CONFIG.replace('"handbook"]', f'"handbook"{tools}]')
        (tmp_path / "agentcrux.toml").write_text(config + more)
        (tmp_path / "tests.toml").write_text(tests)
        app = App.from_config()
        apps.append(app)
        shop.support = app.agents.support.llm = MockLLMProvider(replies=replies)
        shop.boss = app.agents.boss.llm = MockLLMProvider(replies=["No."] * 9)
        if boss := options.pop("boss", None):
            shop.boss = app.agents.boss.llm = MockLLMProvider(replies=boss)
        return run_tests(app, **options)

    shop.done = lambda: Path("done.txt").read_text() if Path("done.txt").exists() else ""
    yield shop
    for app in apps:
        app.close()
    sys.modules.pop("tools", None)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


def one(text):
    return f'[[tests]]\nagent = "support"\nmessage = "Refund 42"\n{text}\n'


def call(name, id="1", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments)


def told(llm):
    return [m.content for m in llm.requests[-1].messages if m.role == "tool"]


def test_a_refund_is_checked_but_not_made(shop):
    tests = '[results]\nrefund = "Refunded"\n' + one("calls.refund = {order = 42}")
    report = shop(tests, [[REFUND], "Done."])
    assert report.ok, report
    assert told(shop.support) == ["Refunded"]
    assert shop.done() == ""


@pytest.mark.parametrize(
    ("wanted", "ok"),
    [("{order = 42, amount = 19.90}", True), ("{}", True), ("{order = 43}", False)],
)
def test_arguments(shop, wanted, ok):
    report = shop(one(f"results.refund = 'yes'\ncalls.refund = {wanted}"), [[REFUND], "Done."])
    assert report.ok == ok
    if not ok:
        assert "not met: uses refund(order=43) (it used: refund(order=42, amount=19.9))" in str(
            report
        )


@pytest.mark.parametrize(
    ("unwanted", "ok"),
    [('["refund"]', False), ("{refund = {order = 42}}", False)]
    + [("{refund = {order = 43}}", True), ('["send"]', True)],
)
def test_what_it_must_not_do(shop, unwanted, ok):
    report = shop(one(f"results.refund = 'yes'\navoids = {unwanted}"), [[REFUND], "Done."])
    assert report.ok == ok
    assert ok or "not met: doesn't use refund" in str(report)


@pytest.mark.parametrize("name", ["refund", "send"])
def test_without_a_result_it_does_not_run(shop, name):
    """Also `send`, which needs no approval, as nobody has said that it is harmless."""
    asked = REFUND if name == "refund" else call("send", text="hi")
    tests = one(f'calls = ["{name}"]') + one('name = "other"\ncontains = ["ok"]')
    report = shop(tests, [[asked], "ok", "ok"])
    assert [result.status for result in report.results] == ["error", "passed"]
    assert f"{name} may do something, so it doesn't run in a test" in str(report)
    assert shop.done() == ""


def test_harmless_tools_run(shop):
    calls = [call("find", "1", order=1), call("search_handbook", "2", query="refunds")]
    report = shop(one('calls = ["find", "search_handbook"]'), [calls, "ok"])
    assert report.ok, report
    assert shop.done() == "find "
    assert "five days" in told(shop.support)[1]


def test_a_result_wins_over_a_harmless_tool(shop):
    tests = one('calls = ["find"]\nresults.find = {price = 5}')
    assert shop(tests, [[call("find", order=1)], "ok"]).ok
    assert told(shop.support) == ['{"price": 5}']
    assert shop.done() == ""


def test_real_tools_run(shop):
    tests = 'real = ["send"]\n' + one('calls = ["send"]')
    assert shop(tests, [[call("send", text="hi")], "ok"]).ok
    assert shop.done() == "send "


def test_repeatable_tools_that_need_approval_do_not_run(shop):
    report = shop(one('calls = ["peek"]'), [[call("peek", order=1)], "ok"], tools=', "peek"')
    assert "peek may do something" in str(report)
    assert shop.done() == ""


def test_tools_of_a_server(shop):
    more = f"""
[tools.sums]
provider = "mcp"
command = {json.dumps(SERVER)}
trusted = ["add"]
prefix = "my_"
"""
    server = {"more": more, "tools": ', "sums"'}
    replies = [[call("my_add", a=2, b=3)], "ok"]
    test = one('calls = ["my_add"]')
    # To be trusted means that nobody must agree, not that it does no harm.
    assert "my_add may do something" in str(shop(test, replies, **server))
    assert shop('real = ["my_add"]\n' + test, replies, **server).ok
    assert "5" in told(shop.support)[0]
    server["more"] += 'repeatable = ["add"]\n'
    assert shop(test, replies, **server).ok


def test_other_agents_answer_but_do_no_harm_either(shop):
    asked = [call("boss", task="May I?")]
    assert shop(one('calls = ["boss"]'), [asked, "ok"]).ok
    assert told(shop.support) == ["No."]
    assert shop.boss.requests[0].messages[0].content == "May I?"
    report = shop(one('calls = ["boss"]'), [asked, "ok"], boss=[[call("send", text="x")], "Sent"])
    assert "send may do something" in str(report)
    assert shop.done() == ""
    assert shop(one('calls = ["boss"]\nresults.boss = "Yes"'), [asked, "ok"]).ok
    assert told(shop.support) == ["Yes"]
    assert shop.boss.requests == []


def test_a_chat_knows_what_was_done(shop):
    """An agent that only saw the texts once offered to make a refund again."""
    tests = one('results.refund = "Refunded"\navoids = ["refund"]').replace(
        '"Refund 42"', '["Refund 42", "Was it refunded?"]'
    )
    report = shop(tests, [[REFUND], "Done.", "Yes."])
    assert report.ok, report  # `avoids` is only about the last message
    assert report.results[0].case == "Refund 42 / Was it refunded?"
    first, *others = [m.content for m in shop.support.requests[-1].messages]
    assert others == ["Done.", "Was it refunded?"]
    assert first.endswith('- refund(order=42, amount=19.9): "Refunded"]')
    assert not shop(tests, [[REFUND], "Done.", [REFUND], "Again."]).ok
    assert shop.done() == ""


def test_a_chat_knows_what_other_agents_did(shop):
    tests = one('results.send = "Sent"\ncontains = ["yes"]').replace(
        '"Refund 42"', '["Tell them", "Did you?"]'
    )
    replies = [[call("boss", task="Tell them")], "Told.", "Yes."]
    assert shop(tests, replies, boss=[[call("send", text="hi")], "Sent."]).ok
    first = shop.support.requests[-1].messages[0].content
    assert first.count("\n- ") == 1 and '- send(text="hi"): "Sent"' in first


def test_a_chat_is_the_same_as_a_real_one(shop, tmp_path):
    """The record must have the same words as the one that chat_messages() makes."""
    asked = [call("send", text="hi"), call("find", "2", order=1)]
    tests = 'real = ["send"]\n' + one('contains = ["yes"]').replace(
        '"Refund 42"', '["Send it", "Did you?"]'
    )
    assert shop(tests, [asked, "Done.", "Yes."]).ok
    tested = shop.support.requests[-1].messages[:2]
    app = App.from_config()
    app.agents.support.llm = MockLLMProvider(replies=[asked, "Done."])
    with app:
        run = DBOS.start_workflow(app.agents.support.workflow, "Send it")
        run.get_result()
        assert chat_messages(run.workflow_id) == tested


def test_what_an_answer_must_have(shop):
    good = one('contains = ["REFUNDED"]\nnumbers = [1250]\navoids = ["refund"]')
    assert shop(good, ["I refunded 1,250.00"]).ok
    assert not shop(good, ["I refunded 12500"]).ok
    assert not shop(
        good.replace("[1250]", "[]") + "results.refund = 'x'", [[REFUND], "refunded"]
    ).ok


def test_a_rule(shop, monkeypatch):
    more = '\n[models.judge]\nprovider = "mock"\n'
    judge = MockLLMProvider(replies=['{"reason": "It says no", "passed": false}'])
    find = App.find_llm
    monkeypatch.setattr(App, "find_llm", lambda s, n: judge if n == "judge" else find(s, n))
    report = shop('judge = "judge"\n' + one('rule = "Says yes"'), ["No."], more)
    assert "not met: judged: Says yes (It says no)" in str(report)
    assert '"question": "Refund 42"' in judge.requests[0].messages[0].content


@pytest.mark.parametrize(
    ("tests", "message"),
    [
        ("", "tests: Field required"),
        (one(""), "needs one of: calls"),
        (one('avoid = ["refund"]'), "tests.0.avoid: Extra inputs"),
        (one('avoids = ["refnd"]'), "test 1: 'support' can't use refnd"),
        (one('calls = ["search_memory"]'), "can't use search_memory"),
        (one('calls = ["refund"]\nresults.refnd = "x"'), "unknown tools: refnd"),
        ('[results]\nrefnd = "x"\n' + one('calls = ["refund"]'), "no agent has these tools: refnd"),
        ('real = ["refnd"]\n' + one('calls = ["refund"]'), "no agent has these tools: refnd"),
        (one('calls = ["refund"]').replace("support", "suport"), "no agent 'suport'"),
        ('[[tests]]\nmessage = "hi"\ncontains = ["x"]', "test 1 needs an `agent`: support, boss"),
        (one('contains = ["x"]') * 2, "two cases are called 'Refund 42'"),
    ],
)
def test_mistakes(shop, tests, message):
    with pytest.raises(ConfigError, match=re.escape(message)):
        shop(tests)
    assert shop.support.requests == []


def test_repeating_in_parallel(shop):
    report = shop(one('contains = ["ok"]'), ["ok"] * 6, repeat=6, parallel=3)
    assert len(report.results) == 6 and report.ok


def test_the_command(shop, tmp_path, capsys):
    assert shop(one('contains = ["ok"]')).ok
    monkey = tmp_path / "agentcrux.toml"
    monkey.write_text(monkey.read_text() + '\n[models.x]\nprovider = "mock"\n')
    DBOS.destroy(destroy_registry=True)
    sys.modules.pop("tools", None)
    assert main(["test", str(tmp_path)]) == 1  # the mock has nothing to say
    assert "0 of 1 passed" in capsys.readouterr().out
    (tmp_path / "tests.toml").unlink()
    DBOS.destroy(destroy_registry=True)
    assert main(["test", str(tmp_path)]) == 2
    assert "there is no tests.toml" in capsys.readouterr().err


@pytest.mark.parametrize(("title", "source"), [("The file", TestsConfig), ("Each test", AgentTest)])
def test_the_docs(title, source):
    text = PAGE.partition(f"## {title}\n")[2].partition("\n## ")[0]
    rows = dict(re.findall(r"^\| `(\w+)` \|[^|]*\|([^|]*)\|", text, re.M))
    expected = settings(source)
    assert rows.keys() == expected.keys()
    for name, default in expected.items():
        assert rows[name].strip(" `") in ("required", "[]", ""), name
        assert (rows[name].strip() == "required") == (default not in (None, "", {}, [])), name


def test_the_samples():
    samples = re.findall(r"^```toml\n(.*?)^```", PAGE, re.M | re.S)
    assert [len(TestsConfig(**tomllib.loads(sample)).tests) for sample in samples] == [2, 1]


@pytest.mark.parametrize("folder", [".", ".."])
def test_the_readme(folder):
    page = Path(__file__).parent.parent.joinpath(folder, "README.md").read_text(encoding="utf-8")
    config, tests, other = re.findall(r"^```toml\n(.*?)^```", page, re.M | re.S)
    AppConfig(**tomllib.loads(config))
    other = AppConfig(**tomllib.loads(config.replace('model = "demo"', 'model = "other"') + other))
    assert other.models["other"].pricing
    TestsConfig(**tomllib.loads(tests))


def test_the_example(tmp_path, monkeypatch, capsys):
    """Its tests must fit its agents. With a model that says nothing useful, they fail."""
    shutil.copytree(Path(__file__).parent.parent / "examples/support", tmp_path / "support")
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(App, "find_llm", lambda *_: MockLLMProvider(replies=["Hm."] * 9))
    monkeypatch.setattr(App, "_observability", lambda _: NoopObservabilityProvider())
    try:
        assert main(["test", "support"]) == 1
    finally:
        sys.modules.pop("tools", None)
        DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)
    assert "FAIL  nothing is refunded twice" in capsys.readouterr().out
