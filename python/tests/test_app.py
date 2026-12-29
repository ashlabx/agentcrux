"""Programs described in an agentcrux.toml. The long test runs examples/incident."""

import contextlib
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import pytest
from dbos import DBOS, DBOSClient
from pydantic import BaseModel

from agentcrux import AgentCruxError, ConfigError, Message, ToolBlocked
from agentcrux.app import App, load_app, run_once
from agentcrux.cli import main
from agentcrux.dbos import OFFER, answer, open_questions
from agentcrux.tools import Edit, Reject, Respond

HERE = Path(__file__).parent
QUIET = '\n[observability]\nprovider = "noop"\n'  # a console may be running on this computer
CONFIG = """
name = "shop"
model = "mock"
models.mock.provider = "mock"

[agents.clerk]
about = "Ask the clerk."
instructions = "You are a clerk."
tools = ["look", "pay"]
approval = ["pay"]

[agents.boss]
instructions = "You are the boss."
"""
TOOLS = '''
from agentcrux import tool

def look(item: str) -> str:
    """Look something up."""
    return item

@tool(repeatable=True)
def pay(amount: float) -> str:
    """Pay."""
    return "paid"

@tool(needs_approval=True)
def delete(item: str) -> str:
    """Delete something."""
    return "gone"

NUMBER = 5
'''


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A program's folder. Nothing of it stays behind."""
    monkeypatch.delenv("AGENTCRUX_MODEL", raising=False)
    monkeypatch.setattr(sys, "path", [*sys.path])
    monkeypatch.chdir(tmp_path)
    (tmp_path / "agentcrux.toml").write_text(CONFIG + QUIET)
    (tmp_path / "tools.py").write_text(TOOLS)
    yield tmp_path
    for name in ("tools", "workflow"):
        sys.modules.pop(name, None)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


def test_agents_get_what_the_config_says(folder):
    app = App.from_config()
    clerk = app.agents.clerk
    assert [(t.name, t.needs_approval, t.repeatable) for t in clerk.tools] == [
        ("look", False, False),
        ("pay", True, True),
    ]
    assert not sys.modules["tools"].pay.needs_approval  # only for this agent
    assert app.agents["boss"].tools == []
    with pytest.raises(ConfigError, match="no agent 'bos'.*clerk, boss"):
        _ = app.agents.bos


def test_the_config_can_not_take_an_approval_away(folder):
    text = CONFIG.replace('["look", "pay"]', '["delete"]').replace('approval = ["pay"]', "")
    (folder / "agentcrux.toml").write_text(text + QUIET)
    (found,) = App.from_config().agents.clerk.tools
    assert found.needs_approval


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('"look", ', '"lok", ', "no function 'lok' in tools.py"),
        ('"look", ', '"NUMBER", ', "no function 'NUMBER'"),
        ('approval = ["pay"]', 'approval = ["play"]', "not among its tools: play"),
        ('approval = ["pay"]', 'aproval = ["pay"]', "agents.clerk.aproval: Extra inputs"),
        ('model = "mock"', 'model = "opus"', "neither like anthropic:claude-opus-5-6"),
        ('model = "mock"', "", "model: Field required"),
        ('name = "shop"', 'name = "My shop"', "3 to 30 characters"),
        ('name = "shop"', "name = shop", "agentcrux.toml: "),
    ],
)
def test_mistakes_in_the_config(folder, old, new, message):
    assert old in CONFIG
    (folder / "agentcrux.toml").write_text(CONFIG.replace(old, new, 1) + QUIET)
    with pytest.raises(ConfigError, match=message):
        App.from_config()


def test_the_model_can_come_from_the_environment(folder, monkeypatch):
    monkeypatch.setenv("AGENTCRUX_MODEL", "mock:small")
    assert App.from_config().agents.boss.llm.config.model == "small"


def test_there_must_be_a_config_and_one_app(folder, capsys):
    (folder / "workflow.py").write_text("")
    with pytest.raises(ConfigError, match="one app"):
        load_app(folder)
    (folder / "agentcrux.toml").unlink()
    with pytest.raises(ConfigError, match="no agentcrux.toml"):
        App.from_config()
    assert main(["run", str(folder)]) == 2
    assert "no agentcrux.toml" in capsys.readouterr().err


class Answer(BaseModel):
    text: str


def test_a_workflow_with_its_agents(folder):
    app = App.from_config()
    boss = app.agents.boss

    @app.workflow
    def double(text):
        return text * 2

    @app.workflow
    def everything(text, history=()):
        return [
            boss(text, history),
            boss(text, output=Answer).text,
            app.together(boss, double, task=text),
            [found.text for found in app.each(boss, ["a", "b"], output=Answer)],
            app.each(double, ["a", "b"]),
        ]

    with app:
        assert everything("hi", [Message.user("before")]) == [
            "You said: hi",
            "text",
            ["You said: hi", "hihi"],
            ["text", "text"],
            ["aa", "bb"],
        ]
        with pytest.raises(ConfigError, match="only an agent"):
            app.each(double, ["a"], output=Answer)
    with pytest.raises(ConfigError, match="name of an agent"):
        app.workflow(lambda_named("boss"))


def lambda_named(name):
    def function(text):
        return text

    function.__name__ = name
    return function


def test_without_a_workflow_the_agents_are_offered(folder, monkeypatch):
    offered = []
    monkeypatch.setattr("agentcrux.app.serve", lambda *workflows: offered.extend(workflows))
    load_app(folder).serve()
    assert [(w.dbos_function_name, w.__doc__) for w in offered] == [
        ("clerk", "Ask the clerk."),
        ("boss", ""),
    ]


def test_runs_that_can_not_go_on_are_named(folder, capsys):
    app = App.from_config()
    double = app.workflow(lambda_named("double"))
    with app:
        run = DBOS.start_workflow(double, "x")
        run.get_result()
    with contextlib.closing(sqlite3.connect(folder / "workflows.db")) as db, db:
        db.execute("UPDATE workflow_status SET status = 'PENDING', application_version = 'old'")
    with app:
        assert run.workflow_id in capsys.readouterr().out


@pytest.mark.parametrize(
    ("decision", "result"),
    [
        (True, "sent hi"),
        (Edit({"text": "hello"}), "sent hello"),
        (Respond("by hand"), "by hand"),
        (Reject("too early"), "blocked: too early"),
        (False, "blocked: send was declined"),
    ],
)
def test_a_step_that_needs_approval(folder, decision, result):
    app = App.from_config()
    sent = []

    @run_once(needs_approval=True)
    def send(text):
        sent.append(text)
        return f"sent {text}"

    @app.workflow
    def work(text):
        try:
            return send(text)
        except ToolBlocked as exc:
            return f"blocked: {exc}"

    with app:
        run = DBOS.start_workflow(work, "hi")
        end = time.monotonic() + 20
        while not (found := open_questions()):
            assert time.monotonic() < end
            time.sleep(0.05)
        assert sent == []
        assert (found[0].asker, found[0].call.arguments) == ("send", {"text": "hi"})
        answer(found[0], decision)
        assert run.get_result() == result
    assert len(sent) == result.startswith("sent")


def test_an_incident_with_two_crashes(tmp_path):
    """The first fix is the wrong one, and the program is killed twice on the way."""
    folder = tmp_path / "incident"
    unwanted = shutil.ignore_patterns("*.db*", "shop.json", "__pycache__")
    shutil.copytree(HERE.parent / "examples" / "incident", folder, ignore=unwanted)
    with (folder / "agentcrux.toml").open("a") as file:
        file.write(QUIET)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    # So that a relative PYTHONPATH still works in another folder.
    env["PYTHONPATH"] = os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p)
    env.pop("AGENTCRUX_MODEL", None)
    programs = []

    def start():
        program = subprocess.Popen(
            [sys.executable, str(HERE / "incident_app.py"), str(folder)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        programs.append(program)
        assert program.stdout.readline().startswith("Ready to run handle_incident")

    def crash():
        programs[-1].kill()
        programs[-1].wait()

    client = None
    try:
        start()
        url = f"sqlite:///{(folder / 'workflows.db').as_posix()}"
        client = DBOSClient(system_database_url=url)
        options = {"queue_name": OFFER, "workflow_name": "handle_incident"}
        run = client.enqueue(options, "Customers can't pay")
        end = time.monotonic() + 60
        while not client.list_workflows(name="support_analyst"):
            assert time.monotonic() < end
            time.sleep(0.02)
        crash()  # while the investigators work
        start()
        asked = {}
        while run.get_status().status in ("ENQUEUED", "PENDING"):
            assert time.monotonic() < end, asked
            for question in open_questions(client=client):
                if question.id not in asked:
                    if len(asked) == 1:
                        crash()  # while it waits for a person
                        start()
                    asked[question.id] = question.call.name
                    answer(question, True, client=client)
            time.sleep(0.05)
        assert run.get_result().startswith("Solved. The cause: payments has only 5")
        assert [*asked.values()] == ["roll_back", "change_setting", "publish"]
        shop = json.loads((folder / "shop.json").read_text("utf-8"))
        assert shop["payments.db_connections"] == 50
        assert shop["status_page"] == ["Paying failed. Nobody was charged. Please order again."]
        if sys.platform != "win32":
            programs[-1].send_signal(signal.SIGINT)
            assert programs[-1].wait(20) == 0
    finally:
        if client:
            client.destroy()
        for program in programs:
            program.kill()
            program.communicate()


def test_the_extra_is_named(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "agentcrux.app", None)
    assert main(["run", str(tmp_path)]) == 2
    assert "agentcrux[dbos]" in capsys.readouterr().err
    assert issubclass(ConfigError, AgentCruxError)
