"""What agentcrux.toml can switch on, apart from the basics in test_app.py."""

import json
import re
import sys
import time
from pathlib import Path

import pytest
from dbos import DBOS

from agentcrux import ConfigError, ToolCall
from agentcrux.app import App
from agentcrux.app.config import AgentConfig
from agentcrux.llm import MockLLMProvider
from agentcrux.workflows import answer, open_questions

SERVER = [sys.executable, str(Path(__file__).with_name("mcp_server.py"))]
TOP = """
name = "shop"
model = "mock"
models.mock.provider = "mock"
observability.provider = "noop"  # something may listen on this computer
"""
TOOLS = '''
import time
from pydantic import BaseModel
from agentcrux import ToolBlocked, ToolResult

class Answer(BaseModel):
    text: str

def look(item: str) -> str:
    """Look something up."""
    if item == "slow":
        time.sleep(2)
    return item * 10

def no_gold(call):
    if call.arguments["item"] == "gold":
        raise ToolBlocked("not gold")

def shout(call, result):
    return ToolResult(output=str(result.output).upper(), error=result.error)
'''


@pytest.fixture
def make(tmp_path, monkeypatch):
    """Makes an app from a config. Nothing of it stays behind."""
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tools.py").write_text(TOOLS)

    def make(agent='instructions = "Help."', more="", replies=()):
        text = f"{TOP}\n[agents.clerk]\n{agent}\n{more}"
        (tmp_path / "agentcrux.toml").write_text(text, encoding="utf-8")
        app = App.from_config()
        if replies:
            app.agents.clerk.llm = MockLLMProvider(replies=replies)
        return app

    yield make
    sys.modules.pop("tools", None)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


def call(name, id="1", **arguments):
    return ToolCall(id=id, name=name, arguments=arguments)


def ask(app, text="hi"):
    """What the agent answers, and what its tools returned."""
    with app:
        result = DBOS.start_workflow(app.agents.clerk.workflow, text).get_result()
    last = app.agents.clerk.llm.requests[-1].messages
    return result, [message.content for message in last if message.role == "tool"]


def server(**options):
    lines = [f"{name} = {json.dumps(value)}" for name, value in options.items()]
    return "\n".join(["[tools.sums]", 'provider = "mcp"', *lines])


def test_instructions_from_a_file(make, tmp_path):
    (tmp_path / "clerk.md").write_text("Sei höflich.", encoding="utf-8")
    app = make('instructions_file = "clerk.md"', replies=["ok"])
    ask(app)
    assert app.agents.clerk.llm.requests[0].system == "Sei höflich."


def test_checks_before_and_after_a_tool(make):
    agent = 'instructions = "Help."\ntools = ["look"]\nbefore = "no_gold"\nafter = "shout"'
    calls = [[call("look", "1", item="gold"), call("look", "2", item="tin")], "done"]
    _, (gold, tin) = ask(make(agent, replies=calls))
    assert "not gold" in gold.lower()
    assert tin == "TIN" * 10


def test_limits(make):
    agent = (
        'instructions = "Help."\ntools = ["look"]\ntimeout = 0.3\nmax_result_chars = 40\n'
        "parallel = false\nrecord_content = true\nmax_rounds = 2"
    )
    calls = [[call("look", "1", item="slow"), call("look", "2", item="0123456789")], "done"]
    _, (slow, long) = ask(make(agent, replies=calls))
    assert "0.3" in slow
    assert long != "0123456789" * 10


def test_an_agent_that_answers_with_a_model(make):
    app = make('instructions = "Help."\noutput = "Answer"')
    clerk = app.agents.clerk

    @app.workflow
    def work(text):
        alone, (together,), (each,) = (
            clerk(text),
            app.together(clerk, task=text),
            app.each(clerk, [text]),
        )
        return [type(found).__name__ + found.text for found in (alone, together, each)]

    with app:
        assert work("hi") == ["Answertext"] * 3
        # Other programs, and the chat, get plain data.
        assert DBOS.start_workflow(clerk.workflow, "hi").get_result() == {"text": "text"}


def test_a_long_conversation_is_shortened(make):
    calls = [call("look", str(n), item="x" * 100) for n in range(6)]
    agent = 'instructions = "Help."\ntools = ["look"]'
    app = make(agent, "[context]\nmax_tokens = 1000", replies=[*calls, "done"])
    ask(app)
    sizes = [len(str(request.messages)) for request in app.agents.clerk.llm.requests]
    assert sizes[3] < sizes[2]  # it grows until it is too long
    id = app.chats.recent()[0].id
    assert len(app.chats.load(id).messages) == 14  # what is saved stays whole


def test_summaries_can_have_a_model_of_their_own(make):
    more = '[context]\nprovider = "summarize"\nmax_tokens = 1000\nmodel = "mock:small"'
    app = make('instructions = "Help."\ntools = ["look"]', more)
    assert app.context.llm.config.model == "small"
    # Without one, each agent's own model writes them.
    assert make(more=more.replace('\nmodel = "mock:small"', "")).context.provider == "summarize"


def test_metrics(make):
    app = make('instructions = "Help."\ntools = ["look"]', '[metrics]\nprovider = "in_memory"')
    app.agents.clerk.llm = MockLLMProvider(
        replies=[call("look", item="x"), "done"], metrics=app.metrics
    )
    ask(app)
    counters = {name.partition("{")[0] for name in app.metrics.snapshot()["counters"]}
    assert {"tool.calls", "llm.calls"} <= counters
    assert app._llm("mock").metrics is app.metrics


def test_a_server_whose_tools_wait_unless_trusted(make, monkeypatch):
    monkeypatch.setenv("SHOP_KEY", "secret")
    more = server(
        command=SERVER, only=["add", "files/read.text"], trusted=["files/read.text"], prefix="my_"
    )
    more += '\nenv = {KEY = "key ${SHOP_KEY}"}'
    replies = [
        [
            ToolCall(id="1", name="my_files_read_text", arguments={"name": "KEY"}),
            call("my_add", "2", a=1, b=2),
        ],
        "done",
    ]
    app = make('instructions = "Help."\ntools = ["sums"]', more, replies)
    with app:
        run = DBOS.start_workflow(app.agents.clerk.workflow, "hi")
        end = time.monotonic() + 30
        while not (found := open_questions()):
            assert time.monotonic() < end
            time.sleep(0.05)
        assert [question.call.name for question in found] == ["my_add"]
        answer(found[0], True)
        assert run.get_result() == "done"
    results = {m.tool_call_id: m.content for m in app.agents.clerk.llm.requests[-1].messages}
    assert "key secret" in results["1"]
    assert "3" in results["2"]
    assert app.servers["sums"]._connection is None  # the server was stopped


CLERK = 'instructions = "Help."\n'


@pytest.mark.parametrize(
    ("agent", "more", "message"),
    [
        ("", "", "either `instructions` or `instructions_file`"),
        (CLERK + 'instructions_file = "a.md"', "", "either `instructions` or"),
        ('instructions_file = "a.md"', "", r"agents.clerk.instructions_file: .*a\.md"),
        ('instructions_file = "empty.md"', "", "the file is empty"),
        (CLERK + 'before = "nothing"', "", "agents.clerk.before: there is no function 'nothing'"),
        (CLERK + 'after = "Answer"', "", "agents.clerk.after: there is no function 'Answer'"),
        (CLERK + 'output = "look"', "", "agents.clerk.output: there is no pydantic model 'look'"),
        (CLERK + "timeout = 0", "", "agents.clerk.timeout: "),
        (CLERK + 'tools = ["sums"]', "", r"no \[tools.sums\] in the config"),
        (CLERK, "[context]\nmax_tokens = 0", "keep_tokens < max_tokens"),
        (CLERK, server(comand=["x"]), "tools.sums: .*comand"),
        (CLERK, server(), "tools.sums: .*either `command` or `url`"),
        (CLERK, server(command=["x", "${NOT_SET_1}"]), "tools.sums.command: .*NOT_SET_1 is not"),
        (CLERK, server(url="http://x", headers={"A": 1}).replace("mcp", "local"), "neither mcp"),
        (CLERK, server(command=["x"]).replace("sums", "look"), "'look' is both in tools.py"),
        (
            CLERK + 'tools = ["sums"]\napproval = ["sums"]',
            server(command=["x"]),
            "'sums' is a server.*tools.sums.trusted",
        ),
    ],
)
def test_mistakes(make, tmp_path, agent, more, message):
    (tmp_path / "empty.md").write_text("\n")
    with pytest.raises(ConfigError, match=message):
        make(agent, more.replace('{"A": 1}', '{A = "1"}'))


def test_an_agent_on_another_computer(make, monkeypatch):
    monkeypatch.setenv("TOKEN", "abc")
    more = '[tools.far]\nprovider = "a2a"\nurl = "http://127.0.0.1:9"\nname = "far"\ntrusted = true'
    more += '\nheaders = {Authorization = "Bearer ${TOKEN}"}'
    app = make('instructions = "Help."\ntools = ["far"]', more)
    assert app.agents.clerk.tools == [app.servers["far"]]
    app.stop()


def test_a_second_model_when_the_first_fails(make):
    more = '[models.main]\nprovider = "fallback"\n'
    more += 'providers = [{provider = "mock"}, {provider = "mock"}]'
    app = make('instructions = "Help."\nmodel = "main"', more)
    with app:
        assert DBOS.start_workflow(app.agents.clerk.workflow, "hi").get_result() == "You said: hi"


def test_the_settings_in_the_docs(make):
    text = Path(__file__).parent.parent.joinpath("docs/apps.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"`(\w+)`", text.partition("An agent needs")[2].partition("### ")[0]))
    assert AgentConfig.model_fields.keys() <= listed
