"""Chatting in the terminal. `typed` stands for the person, and then presses Ctrl-D."""

# ruff: noqa: F811  (a fixture has the name of its import)

import contextlib
import sqlite3
import subprocess
import sys
import time

import pytest
from dbos import DBOS
from test_app import folder, lambda_named  # noqa: F401

from agentcrux import ConfigError, LLMUnavailableError, ToolCall
from agentcrux.app import App, run_once
from agentcrux.cli import main
from agentcrux.cli.chat import chat
from agentcrux.config import LLMLayerConfig
from agentcrux.llm import MockLLMProvider, StreamEvent
from agentcrux.workflows import DBOSClient, chat_messages, streaming


@pytest.fixture
def typed(monkeypatch):
    def typed(*lines):
        left = iter(lines)

        def reply(prompt=""):
            print(prompt, end="")
            try:
                line = next(left)
            except StopIteration:
                raise EOFError from None
            print(line)
            return line

        monkeypatch.setattr("builtins.input", reply)

    return typed


def clerk(*replies):
    """The program with only this agent, which says these things."""
    app = App.from_config()
    del app.agents["boss"]
    app.agents["clerk"].llm = MockLLMProvider(LLMLayerConfig(provider="mock"), replies=replies)
    return app


def talk(app):
    with app:
        chat(*app.offered())


def pay(amount=5):
    return ToolCall(id=f"pay{amount}", name="pay", arguments={"amount": amount})


def test_a_chat_with_an_approval(folder, typed, capsys):
    app = clerk([pay()], "Paid 5.", "You are welcome.")
    typed("Pay 5", "what?", "yes", "", "Thanks")
    talk(app)
    out = capsys.readouterr().out
    assert "clerk: Ask the clerk." in out
    assert "clerk wants to run pay:\n  amount: 5.0\n" in out
    assert out.count("Run it?") == 2  # as "what?" is no answer
    assert "clerk: Paid 5." in out and "clerk: You are welcome." in out
    assert out.endswith("Stopping.\n")
    first, *others = [m.content for m in app.agents["clerk"].llm.requests[-1].messages]
    assert others == ["Paid 5.", "Thanks"]
    # Without this it might think that nothing was paid, and do it again.
    assert first.startswith("Pay 5\n\n[Added by the program, not by the user.")
    assert first.endswith('- pay(amount=5): "paid"]')


def test_what_an_agent_does_is_shown_once(folder, typed, capsys, monkeypatch):
    monkeypatch.setattr(streaming, "_WRITE_EVERY", 0)
    app = clerk([pay()], "Paid 5.")
    llm = app.agents["clerk"].llm
    whole, tries = llm._stream, []

    def stream(request):
        tries.append(1)
        if len(tries) == 2:
            yield StreamEvent(text="Pai")
            raise LLMUnavailableError("lost")
        yield from whole(request)

    monkeypatch.setattr(llm, "_stream", stream)
    typed("Pay 5", "y")
    talk(app)
    out = capsys.readouterr().out
    assert "\n[pay]\n" in out
    assert "\nclerk: Pai [cut off, and starts again]\n\nclerk: Paid 5.\n" in out
    assert out.count("Paid 5.") == 1


def slow(llm, seconds, monkeypatch):
    whole = llm._stream

    def stream(request):
        time.sleep(seconds)
        yield from whole(request)

    monkeypatch.setattr(llm, "_stream", stream)


def test_it_says_that_a_slow_model_is_thinking(folder, typed, capsys, monkeypatch):
    app = clerk([pay()], "Paid 5.")
    slow(app.agents["clerk"].llm, 2.5, monkeypatch)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    typed("Pay 5", "y")
    talk(app)
    out = capsys.readouterr().out
    before, asked, after = out.partition("\nclerk wants to run pay:")
    line = "clerk is thinking... 2 s"
    assert "\rclerk is thinking... 1 s\r" + line in before
    gone = "\r" + " " * len(line) + "\r"
    assert asked and before.endswith(gone)  # nothing is left of it
    assert line + gone + "\nclerk: Paid 5.\n" in after


def test_a_file_gets_no_thinking_line(folder, typed, capsys, monkeypatch):
    app = clerk("Hi.")
    slow(app.agents["clerk"].llm, 1.5, monkeypatch)
    typed("Hello")
    talk(app)
    out = capsys.readouterr().out
    assert "clerk: Hi." in out and "thinking" not in out and "\r" not in out


def test_no_thinking_line_while_a_tool_runs(folder, typed, capsys, monkeypatch):
    app = clerk([pay()], "Paid 5.")
    tool = next(tool for tool in app.agents["clerk"].tools if tool.name == "pay")
    whole = tool.function

    def function(*args, **kwargs):
        time.sleep(1.5)
        return whole(*args, **kwargs)

    monkeypatch.setattr(tool, "function", function)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    typed("Pay 5", "y")
    talk(app)
    out = capsys.readouterr().out
    assert "[pay]" in out and "clerk: Paid 5." in out and "thinking" not in out


def test_a_workflow_shows_only_its_result(folder, typed, capsys):
    app = clerk("From the clerk.")

    @app.workflow
    def ask(text):
        return app.agents["clerk"](text).upper()

    typed("Hello")
    talk(app)
    out = capsys.readouterr().out
    assert "ask: FROM THE CLERK." in out and "From the clerk." not in out


@pytest.mark.parametrize(("why", "told"), [("Too much", "Too much"), ("", "declined")])
def test_saying_no(folder, typed, capsys, why, told):
    app = clerk([pay()], "Not paid.")
    typed("Pay 5", "n", why)
    talk(app)
    assert "clerk: Not paid." in capsys.readouterr().out
    assert told in app.agents["clerk"].llm.requests[-1].messages[-1].content


def test_a_question_that_is_left_for_later(folder, typed, capsys):
    app = clerk([pay()], "Paid 5.")
    with app:
        typed("Pay 5", "later")
        chat(app.agents["clerk"].workflow)
        assert "It goes on waiting" in capsys.readouterr().out
        typed("y")
        chat(app.agents["clerk"].workflow)
    out = capsys.readouterr().out
    assert "Going on with clerk-" in out and ": Pay 5\n" in out
    assert "clerk: Paid 5." in out


def test_a_chat_goes_on_after_a_restart(folder, typed):
    app = clerk("Hello.", [pay()], "Paid 5.", "Yes.")
    with app:
        typed("Hi", "Pay 5", "later")
        chat(app.agents["clerk"].workflow)
        typed("y", "Was it paid?")
        chat(app.agents["clerk"].workflow)
    said = [m.content for m in app.agents["clerk"].llm.requests[-1].messages]
    assert [text.partition("\n")[0] for text in said] == [
        *("Hi", "Hello.", "Pay 5", "Paid 5.", "Was it paid?")
    ]
    assert 'pay(amount=5): "paid"' in said[2]


def test_an_agent_knows_what_still_waits(folder, typed):
    app = clerk([pay()], "It waits for you.", "Not paid.")
    with app:
        typed("Pay 5", "later", "Well?")
        chat(app.agents["clerk"].workflow)
        said = [m.content for m in app.agents["clerk"].llm.requests[-1].messages]
        typed("n", "")
        chat(app.agents["clerk"].workflow)  # as a run that waits keeps the program from ending
    assert "isn't finished yet" in said[1]
    assert "pay(" not in said[0]


def test_an_agent_knows_what_was_done_before_a_failure(folder, typed, capsys):
    app = clerk([pay()], RuntimeError("no luck"), "Paid already.")
    typed("Pay 5", "y", "Try again")
    talk(app)
    assert "clerk failed: " in capsys.readouterr().out
    said = [m.content for m in app.agents["clerk"].llm.requests[-1].messages]
    assert 'pay(amount=5): "paid"' in said[0]
    assert "this failed" in said[1]


@pytest.mark.parametrize(
    ("replies", "result", "times"),
    [(["y", "It went out"], "It went out", 1), (["n"], "sent", 2), (["s"], "failed", 1)],
)
def test_a_step_that_was_interrupted(folder, typed, capsys, replies, result, times):
    sent = []

    @run_once
    def send(text):
        sent.append(text)
        return "sent"

    app = App.from_config()

    @app.workflow
    def mail(text):
        return send(text)

    with app:
        DBOS.start_workflow(mail, "hi").get_result()
    # As a crash leaves it: it is on record that the step began, and nothing more.
    with contextlib.closing(sqlite3.connect(folder / "workflows.db")) as db, db:
        db.execute("UPDATE workflow_status SET status = 'PENDING', output = NULL")
        db.execute("DELETE FROM operation_outputs WHERE function_name = 'send'")
    typed(*replies)
    talk(app)
    out = capsys.readouterr().out
    assert 'send was interrupted, and may have run already:\n  text: "hi"' in out
    assert result in out and len(sent) == times
    with app:
        (run,) = DBOS.list_workflows(name="mail")
        said = chat_messages(run.workflow_id)[0].content
    done = {"y": "It went out", "n": "sent", "s": "Interrupted. It may have run"}[replies[0]]
    assert said.count("- send(") == 1 and f'send(text="hi"): "{done}' in said


def test_choosing_a_workflow(folder, typed, capsys):
    app = App.from_config()
    for name in ("double", "broken"):
        app.workflow(lambda_named(name))
    typed("3", "1", "x")
    talk(app)
    out = capsys.readouterr().out
    assert "1. double\n2. broken\n" in out and out.count("Which one?") == 2


def test_a_run_that_fails_does_not_end_the_chat(folder, typed, capsys):
    app = App.from_config()

    @app.workflow
    def number(text):
        return {"number": int(text)}

    typed("x", "7")
    talk(app)
    out = capsys.readouterr().out
    assert "number failed: invalid literal" in out and 'number: {"number": 7}' in out


def test_a_model_can_not_hide_what_it_asks_for(folder, typed, capsys):
    """Codes for the terminal could wipe out the real arguments, and show others."""
    hidden = ToolCall(id="1", name="pay", arguments={"amount\x1b[2K": "\x1b[1A\r5\n\x9b1A\u202e"})
    typed("Pay", "n", "")
    talk(clerk([hidden], "Not paid."))
    out = capsys.readouterr().out
    assert not {"\x1b", "\x9b", "\r", "\u202e"} & set(out)


def test_only_a_terminal_can_chat(folder, monkeypatch):
    called = []

    class Stop(BaseException):
        pass

    def stop(code):
        raise Stop

    monkeypatch.setattr("os._exit", stop)
    monkeypatch.setattr("agentcrux.cli.chat.chat", lambda *workflows: called.append("chat"))
    monkeypatch.setattr(App, "serve", lambda self: called.append("serve"))
    for terminal in (True, False):
        monkeypatch.setattr("agentcrux.cli.run.has_terminal", lambda found=terminal: found)
        with pytest.raises(Stop):
            main(["run", str(folder)])
    assert called == ["chat", "serve"]


def test_a_program_in_the_background_has_no_terminal():
    """On Windows, its input says that it is one."""
    code = "from agentcrux.cli.run import has_terminal; print(has_terminal())"
    command = [sys.executable, "-c", code]
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert done.stdout.strip() == "False", done.stderr


def test_another_program_gets_the_record_too(folder):
    app = clerk("Hello.")

    @run_once
    def send(text):
        return "x" * 1000

    @app.workflow
    def mail(text):
        send(text)
        return {"sent": True}

    with app:
        id = DBOS.start_workflow(mail, "hi").workflow_id
        DBOS.retrieve_workflow(id).get_result()
    client = DBOSClient(system_database_url=f"sqlite:///{(folder / 'workflows.db').as_posix()}")
    sent, reply = chat_messages(id, client=client)
    assert "x" * 200 + "..." in sent.content  # long results are cut
    assert reply.content == '{"sent": true}'
    with pytest.raises(ConfigError, match="no workflow 'nothing'"):
        chat_messages("nothing", client=client)
    client.destroy()
