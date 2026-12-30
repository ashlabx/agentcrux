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
from agentcrux.tools import Edit, Reject, Respond
from agentcrux.workflows import OFFER, answer, open_questions

HERE = Path(__file__).parent
QUIET = '\n[observability]\nprovider = "noop"\n'  # something may listen on this computer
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
    monkeypatch.setattr("agentcrux.app.program.serve", lambda *workflows: offered.extend(workflows))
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


class Program:
    """An example in a program of its own, with a scripted model."""

    def __init__(self, name, tmp_path):
        self.folder = tmp_path / name
        unwanted = shutil.ignore_patterns("*.db*", "shop.json", "__pycache__")
        shutil.copytree(HERE.parent / "examples" / name, self.folder, ignore=unwanted)
        with (self.folder / "agentcrux.toml").open("a") as file:
            file.write(QUIET)
        self.output = tmp_path / "output.txt"
        self.client = self.process = None
        self.asked = {}

    def start(self, **env):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1", **env}
        # So that a relative PYTHONPATH still works in another folder.
        env["PYTHONPATH"] = os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p)
        env.pop("AGENTCRUX_MODEL", None)
        ready = self.said().count("Ready to run")
        with self.output.open("a") as output:
            command = [sys.executable, str(HERE / "scripted_app.py"), str(self.folder)]
            self.process = subprocess.Popen(
                command,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        self.until(lambda: self.said().count("Ready to run") > ready)
        if self.client is None:
            url = f"sqlite:///{(self.folder / 'workflows.db').as_posix()}"
            self.client = DBOSClient(system_database_url=url)

    def said(self):
        return self.output.read_text() if self.output.exists() else ""

    def until(self, check, seconds=60):
        end = time.monotonic() + seconds
        while not (found := check()):
            assert time.monotonic() < end, self.said()
            time.sleep(0.05)
        return found

    def crash(self):
        self.process.kill()
        self.process.wait()

    def send(self, workflow, text):
        return self.client.enqueue({"queue_name": OFFER, "workflow_name": workflow}, text)

    def question(self):
        """The next one that wasn't answered yet."""

        def new():
            return next(
                (q for q in open_questions(client=self.client) if q.id not in self.asked), None
            )

        question = self.until(new)
        self.asked[question.id] = question.call.name
        return question

    def answer(self, decision):
        question = self.question()
        answer(question, decision, client=self.client)
        return question.call.name

    def stop(self):
        if self.client:
            self.client.destroy()
        if self.process:
            self.crash()


@pytest.fixture
def program(tmp_path):
    started = []

    def make(name):
        started.append(Program(name, tmp_path))
        return started[-1]

    yield make
    for one in started:
        one.stop()


def test_an_incident_with_two_crashes(program):
    """The first fix is the wrong one, and the program is killed twice on the way."""
    app = program("incident")
    app.start()
    run = app.send("handle_incident", "Customers can't pay")
    app.until(lambda: app.client.list_workflows(name="support_analyst"))
    app.crash()  # while the investigators work
    app.start()
    assert app.answer(True) == "roll_back"
    app.until(lambda: open_questions(client=app.client))
    app.crash()  # while it waits for a person
    app.start()
    assert app.answer(True) == "change_setting"
    assert app.answer(True) == "publish"
    assert run.get_result().startswith("Solved. The cause: payments has only 5")
    shop = json.loads((app.folder / "shop.json").read_text("utf-8"))
    assert shop["payments.db_connections"] == 50
    assert shop["status_page"] == ["Paying failed. Nobody was charged. Please order again."]
    if sys.platform != "win32":
        app.process.send_signal(signal.SIGINT)
        assert app.process.wait(20) == 0


@pytest.mark.parametrize("approved", [True, False])
def test_a_complaint(program, approved):
    app = program("complaint")
    app.start()
    run = app.send("handle_complaint", "Order 42 arrived broken. A new one by Friday?")
    app.until(lambda: open_questions(client=app.client))
    app.crash()
    app.start()
    assert app.answer(approved) == "refund"
    assert run.get_result() == "We're sorry. There is no new one by Friday."
    assert app.said().count("Refunding 39.9 for order 42") == approved
    assert app.said().count("Email:") == 1


def test_a_refund_that_crashes_is_not_paid_twice(program):
    app = program("refund")
    app.start(CRASH="1")
    run = app.send("handle_return", "42")
    assert app.process.wait(60) == 1
    app.start()
    question = app.question()
    assert (question.call.name, question.call.interrupted) == ("refund", True)
    answer(question, Respond("It went through"), client=app.client)
    assert run.get_result() == "I refunded 19.90 for order 42."
    assert app.said().count("Refunding 19.9") == 1


def test_the_extra_is_named(monkeypatch, capsys, tmp_path):
    monkeypatch.setitem(sys.modules, "agentcrux.app", None)
    assert main(["run", str(tmp_path)]) == 2
    assert "agentcrux[dbos]" in capsys.readouterr().err
    assert issubclass(ConfigError, AgentCruxError)
