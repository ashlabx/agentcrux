"""What agentcrux.toml can switch on, apart from the basics in test_app.py."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from dbos import DBOS

from agentcrux import ConfigError, ToolCall
from agentcrux.app import App
from agentcrux.app.config import AgentConfig
from agentcrux.code_execution.docker_provider import DockerCodeExecutionProvider
from agentcrux.llm import MockLLMProvider
from agentcrux.workflows import answer, chat_messages, open_questions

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
        command=SERVER,
        only=["add", "files/read.text"],
        trusted=["files/read.text"],
        repeatable=["add"],
        prefix="my_",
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
    sums = app.toolboxes["sums"].tools[0]
    assert [sums.is_repeatable(name) for name in ("my_add", "my_files_read_text")] == [True, False]
    assert app.toolboxes["sums"].tools[0]._connection is None  # the server was stopped


def test_documents(make, tmp_path, capsys):
    (tmp_path / "handbook").mkdir()
    (tmp_path / "handbook/refunds.md").write_text("Refunds take five days.")
    (tmp_path / "handbook/scan.png").write_bytes(b"\x89PNG")
    more = """
[tools.handbook]
provider = "documents"
folder = "handbook"
about = "The staff handbook"
"""
    replies = [call("search_handbook", query="refunds"), "Five days."]
    app = make('instructions = "Help."\ntools = ["handbook"]', more, replies)
    (tool,) = app.agents.clerk.tools
    assert "The documents: The staff handbook" in tool.description
    _, (found,) = ask(app)
    assert "five days" in found
    assert "refunds.md" in found
    out = capsys.readouterr().out
    assert "handbook: read 1 new" in out
    assert "skipped" in out
    with app:
        assert "handbook: read" not in capsys.readouterr().out  # as nothing has changed
    assert (tmp_path / "handbook.db").is_file()


def test_memory(make, tmp_path):
    more = '[tools.notes]\nprovider = "memory"\nsave = "always"\npath = "notes.db"'
    replies = [
        call("save_memory", text="Sam likes tea"),
        call("search_memory", "2", query="tea"),
        "ok",
    ]
    _, (saved, found) = ask(make('instructions = "Help."\ntools = ["notes"]', more, replies))
    assert saved == "Saved."
    assert "Sam likes tea" in found
    assert (tmp_path / "notes.db").is_file()
    more = more.replace("always", "ask")
    DBOS.destroy(destroy_registry=True)
    tools = make('instructions = "Help."\ntools = ["notes"]', more).agents.clerk.tools
    assert [tool.needs_approval for tool in tools] == [False, True]


def test_code(make, tmp_path, monkeypatch):
    # Not every computer can run Linux containers.
    monkeypatch.setattr(DockerCodeExecutionProvider, "_prepare", lambda self: None)
    (tmp_path / "sales.csv").write_text("1,2")
    more = '[tools.sums]\nprovider = "code"\nfiles = ["sales.csv"]\nnetwork = true\ntimeout = 5'
    (tool,) = make('instructions = "Help."\ntools = ["sums"]', more).agents.clerk.tools
    assert (tool.name, tool.needs_approval) == ("run_python", True)  # as it can use the internet
    assert "sales.csv" in tool.description


def wait_for_question():
    end = time.monotonic() + 30
    while not (found := open_questions()):
        assert time.monotonic() < end
        time.sleep(0.05)
    return found


HELPER = """
[agents.helper]
about = "Looks things up"
instructions = "Look."
tools = ["look"]
approval = ["look"]
"""


def test_an_agent_that_asks_another(make):
    replies = [[call("helper", "1", task="tin"), call("helper", "2", task="gold")], "All done."]
    app = make('instructions = "Help."\nagents = ["helper"]', HELPER, replies)
    app.agents.helper.llm = helper = MockLLMProvider(
        replies=[call("look", item="a"), "Found it."] * 2
    )
    with app:
        run = DBOS.start_workflow(app.agents.clerk.workflow, "hi")
        for _ in range(2):  # both wait at the same time, or one after the other
            (question, *_) = wait_for_question()
            assert (question.asker, question.call.name) == ("helper", "look")
            answer(question, True)
            while question.id in [q.id for q in open_questions(question.workflow_id)]:
                time.sleep(0.05)
        assert run.get_result() == "All done."
        record = chat_messages(run.workflow_id)[0].content
    assert record.count('look(item="a"): "aaaaaaaaaa"') == 2  # what the helper did, and only that
    assert "helper(" not in record
    last = app.agents.clerk.llm.requests[-1].messages
    assert [m.content for m in last if m.role == "tool"] == ["Found it."] * 2
    assert {request.messages[0].content for request in helper.requests} == {"tin", "gold"}


CRASHING = """
import os, sys
from pathlib import Path
from dbos import DBOS
from agentcrux import ToolCall
from agentcrux.app import App
from agentcrux.llm import MockLLMProvider
from agentcrux.tools import Respond
from agentcrux.workflows import answer, open_questions
import tools

def pay(amount: int) -> str:
    'Pay.'
    with open("paid.txt", "a") as file:
        file.write("x")
    os._exit(7)

tools.pay = pay
app = App.from_config()

def reply(first, last):
    llm = MockLLMProvider()
    llm.call = lambda request, call=llm.call: call_with(llm, request, first, last)
    return llm

def call_with(llm, request, first, last):
    done = any(message.role == "tool" for message in request.messages)
    return MockLLMProvider(replies=[last if done else first]).call(request)

ask = ToolCall(id="1", name="helper", arguments={"task": "pay"})
app.agents.clerk.llm = reply(ask, "All done.")
app.agents.helper.llm = reply(ToolCall(id="1", name="pay", arguments={"amount": 5}), "Paid it.")
with app:
    if sys.argv[1:] == ["again"]:
        (run,) = DBOS.list_workflows(has_parent=False)
        run = DBOS.retrieve_workflow(run.workflow_id)
    else:
        run = DBOS.start_workflow(app.agents.clerk.workflow, "hi")
    while not (found := open_questions()):
        pass
    print(found[0].asker, found[0].call.name, found[0].call.interrupted)
    answer(found[0], Respond("It went through") if found[0].call.interrupted else True)
    print(run.get_result())
"""


def test_a_crash_while_another_agent_works(make, tmp_path):
    more = HELPER.replace('"look"', '"pay"')
    tools = tmp_path / "tools.py"
    tools.write_text(TOOLS + '\ndef pay(amount: int) -> str:\n    """Pay."""\n')
    make('instructions = "Help."\nagents = ["helper"]', more)
    (tmp_path / "program.py").write_text(CRASHING)

    def run(*arguments):
        command = [sys.executable, "program.py", *arguments]
        done = subprocess.run(command, capture_output=True, text=True, timeout=60, cwd=tmp_path)
        return done.returncode, done.stdout.splitlines(), done.stderr

    code, lines, errors = run()
    assert (code, (tmp_path / "paid.txt").read_text()) == (7, "x"), errors
    code, lines, errors = run("again")
    assert code == 0, errors
    assert lines == ["helper pay True", "All done."]
    assert (tmp_path / "paid.txt").read_text() == "x"  # not paid twice


def test_an_agent_is_told_if_the_other_fails(make):
    replies = [[call("helper", "1", task="tin"), call("look", "2", item="x")], "Sorry."]
    agent = 'instructions = "Help."\nagents = ["helper"]\ntools = ["look"]'
    app = make(agent, HELPER.replace('approval = ["look"]', "max_rounds = 1"), replies)
    app.agents.helper.llm = MockLLMProvider(replies=[call("look", item="a")])
    result, (failed, looked) = ask(app)
    assert result == "Sorry."
    assert "It failed: ToolRoundLimitError" in failed
    assert looked == "x" * 10


def test_an_agent_can_give_data_to_another(make):
    more = HELPER.replace('tools = ["look"]\napproval = ["look"]', 'output = "Answer"')
    replies = [call("helper", task="tin"), "ok"]
    app = make('instructions = "Help."\nagents = ["helper"]', more, replies)
    assert ask(app)[1] == ['{"text": "text"}']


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
        (CLERK + 'agents = ["helpr"]', HELPER, "agents.clerk.agents: there is no agent 'helpr'"),
        (CLERK + 'agents = ["clerk"]', "", "'clerk' could end up giving tasks to itself"),
        (CLERK + 'agents = ["helper"]', HELPER + 'agents = ["clerk"]', "tasks to itself"),
        (CLERK + 'agents = ["helper"]', HELPER.replace("about", "#"), "'helper' needs an `about`"),
        (CLERK, server(comand=["x"]), "tools.sums: .*comand"),
        (CLERK, server(), "tools.sums: .*either `command` or `url`"),
        (CLERK, server(command=["x", "${NOT_SET_1}"]), "tools.sums.command: .*NOT_SET_1 is not"),
        (
            CLERK,
            server(url="http://x", headers={"A": 1}).replace("mcp", "local"),
            "tools.sums: .*'local'",
        ),
        (CLERK, server(command=["x"]).replace("sums", "look"), "'look' is both in tools.py"),
        (
            CLERK + 'tools = ["sums"]\napproval = ["sums"]',
            server(command=["x"]),
            r"'sums' isn't a function. \[tools.sums\]",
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
    assert app.agents.clerk.tools == [app.toolboxes["far"].tools[0]]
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
