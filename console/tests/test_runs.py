"""What the console reads from one project."""
# ruff: noqa: F401, F811

import threading
import time
from sqlite3 import DatabaseError

import pytest
from agentcrux import ConfigError, LLMRequestError, Message, ToolCall
from agentcrux.dbos import agent_step, answer, run_once
from agentcrux.llm import MockLLMProvider, Round
from dbos import DBOS, DBOSClient
from test_dbos import (
    call,
    chats,
    interrupted,
    paid,
    pay,
    script,
    send,
    start,
    url,
    wait_for_questions,
)

from agentcrux_console.runs import Runs, show, trace


@pytest.fixture
def runs(start, chats, tmp_path):
    chats.recent()
    runs = Runs(str(tmp_path / "dbos.db"), str(tmp_path / "chats.db"))
    yield runs
    runs.close()


def nodes(run):
    return [[(node["name"], node["kind"], node["state"]) for node in c] for c in run["columns"]]


# --- what it shows


def test_steps_that_ran_together_share_a_column(start, runs):
    @DBOS.step(name="count")
    def count():
        return {"left": 3}

    child = DBOS.workflow(name="check")(lambda: count())

    def workflow():
        count()
        for handle in [DBOS.start_workflow(child) for _ in range(2)]:
            handle.get_result()
        DBOS.start_workflow(child).get_result()
        return "ok"

    start(workflow).get_result()
    run = runs.get("w")
    check = ("check", "workflow", "done")
    assert nodes(run) == [[("count", "step", "done")], [check, check], [check]]
    assert run["columns"][0][0]["output"] == '{\n  "left": 3\n}'
    assert (run["state"], run["output"], run["cost"]) == ("finished", "ok", None)
    assert run["ended"] >= run["started"]
    inner = runs.get(run["columns"][1][0]["child"])
    assert (inner["name"], inner["parent"]) == ("check", "w")
    assert [r["id"] for r in runs.recent()["runs"]] == ["w"]  # the others are inside it


def test_an_agent_and_its_question(start, runs, chats, pay, paid):
    llm = script(call(), "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats, name="payer"))
    wait_for_questions()
    run = runs.get("w")
    assert nodes(run) == [[("payer", "agent", "waiting")]]
    assert run["state"] == runs.recent()["runs"][0]["state"] == "waiting"
    (question,) = run["questions"]
    assert question["call"]["arguments"] == {"amount": 5}
    assert not question["call"]["interrupted"]
    assert [(p["kind"], p.get("state")) for p in run["columns"][0][0]["trace"]] == [
        ("asked", None),
        ("tool", "waiting"),
    ]

    runs.answer("w", question["id"], {"type": "edit", "arguments": {"amount": 6}})
    now = runs.get("w")
    assert now["questions"] == [] or now["state"] == "finished"
    with pytest.raises(ConfigError, match="answered already"):
        runs.answer("w", question["id"], {"type": "approve"})
    handle.get_result()
    assert paid == [6]
    run = runs.get("w")
    assert nodes(run) == [[("payer", "agent", "done")]]
    assert (run["tool_calls"], run["answered"]) == (1, False)
    assert [event["text"] for event in run["events"]] == [
        "Run started",
        "pay needs approval",
        "pay: Approved with changes",
        "Run finished",
    ]


def test_an_answer_that_the_program_has_not_seen(start, runs, chats, pay, paid, monkeypatch):
    llm = script(call(), "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats))
    (question,) = wait_for_questions()
    with monkeypatch.context() as stopped:
        stopped.setattr(runs.client, "send", lambda *args, **kwargs: None)
        runs.answer("w", question.id, {"type": "approve"})
    run = runs.get("w")
    assert (run["state"], run["questions"], run["answered"]) == ("unfinished", [], True)
    assert nodes(run) == [[("agent", "agent", "unfinished")]]
    answer(question, True)
    handle.get_result()
    assert paid == [5]


def test_a_question_deep_inside_shows_on_the_outer_run(start, runs, chats, pay):
    child = DBOS.workflow(name="inner")(
        lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats).text
    )
    handle = start(lambda: DBOS.start_workflow(child).get_result())
    wait_for_questions()
    run = runs.get("w")
    assert run["state"] == runs.recent()["runs"][0]["state"] == "waiting"
    assert nodes(run) == [[("inner", "workflow", "waiting")]]
    (question,) = run["questions"]
    runs.answer(question["workflow_id"], question["id"], {"type": "decline"})
    handle.get_result()


@pytest.mark.parametrize(
    ("reply", "state", "shown"),
    [
        ({"type": "run_again"}, "done", "sent 5"),
        ({"type": "respond", "text": "it went out"}, "done", "it went out"),
        ({"type": "reject", "reason": "no need"}, "failed", "Declined: no need"),
    ],
)
def test_an_interrupted_step(interrupted, runs, send, reply, state, shown):
    handle = interrupted(send, 5)
    wait_for_questions()
    run = runs.get("w")
    assert nodes(run) == [[("send", "once", "waiting")]]
    assert run["questions"][0]["call"]["interrupted"]
    with pytest.raises(ConfigError, match="may have run already"):
        runs.answer("w", run["questions"][0]["id"], {"type": "approve"})
    runs.answer("w", run["questions"][0]["id"], reply)
    while handle.get_status().status == "PENDING":
        time.sleep(0.05)
    run = runs.get("w")
    assert nodes(run) == [[("send", "once", state)]]
    node = run["columns"][0][0]
    assert shown in (node["output"], node["error"])


@pytest.mark.parametrize(
    ("reply", "state", "shown", "event"),
    [
        ({"type": "approve"}, "done", "sent 5", "Approved"),
        ({"type": "edit", "arguments": {"amount": 6}}, "done", "sent 6", "Approved with changes"),
        ({"type": "respond", "text": "by hand"}, "done", "by hand", "Answered: by hand"),
        ({"type": "decline"}, "failed", "Declined", "Declined"),
    ],
)
def test_a_step_that_needs_approval(start, runs, reply, state, shown, event):
    @run_once(needs_approval=True)
    def publish(amount):
        return f"sent {amount}"

    handle = start(lambda: publish(5))
    wait_for_questions()
    run = runs.get("w")
    assert nodes(run) == [[("publish", "once", "waiting")]]
    runs.answer("w", run["questions"][0]["id"], reply)
    while handle.get_status().status == "PENDING":
        time.sleep(0.05)
    run = runs.get("w")
    assert nodes(run) == [[("publish", "once", state)]]
    node = run["columns"][0][0]
    assert shown in (node["output"], node["error"])
    texts = [event["text"] for event in run["events"]]
    assert texts[1:3] == ["publish needs approval", f"publish: {event}"]


def test_failures(start, runs, chats):
    class Broken(MockLLMProvider):
        def call(self, request):
            raise LLMRequestError("bad key")

    with pytest.raises(LLMRequestError):
        start(lambda: agent_step(Broken(), "Go", [], chats=chats)).get_result()
    run = runs.get("w")
    assert nodes(run) == [[("agent", "agent", "failed")]]
    assert (run["state"], run["error"]) == ("failed", "LLMRequestError: bad key")
    assert run["columns"][0][0]["error"] == "LLMRequestError: bad key"


def test_a_step_that_was_not_finished(start, runs):
    release = threading.Event()

    @run_once
    def slow():
        release.wait(20)

    handle = start(slow)
    while not (run := runs.get("w"))["columns"]:
        time.sleep(0.01)
    assert nodes(run) == [[("slow", "once", "unfinished")]]
    assert run["state"] == "unfinished"
    release.set()
    handle.get_result()


def test_the_list_is_cut_but_not_what_waits(start, runs, chats, pay):
    llm = script(call(), "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats), "old")
    wait_for_questions()
    for id in ("a", "b", "c"):
        start(lambda: None, id).get_result()
    found = runs.recent(limit=2)
    assert ([run["id"] for run in found["runs"]], found["more"]) == (["c", "b", "old"], True)
    runs.answer("old", wait_for_questions()[0].id, {"type": "decline"})
    handle.get_result()


def test_searching(start, runs):
    for id in ("refund-1", "refund-2", "invoice"):
        start(lambda: None, id).get_result()

    def found(**options):
        result = runs.recent(**options)
        return [run["id"] for run in result["runs"]], result["more"]

    assert found(search="REFUND") == (["refund-2", "refund-1"], False)
    assert found(search="refund", limit=1) == (["refund-2"], True)
    assert found(search="refund", state="failed") == ([], False)
    assert found(state="finished")[0] == ["invoice", "refund-2", "refund-1"]


def test_what_is_known_about_a_question(start, runs, chats, pay):
    llm = script(call(), "Done")

    def workflow():
        DBOS.run_step({"name": "look"}, lambda: "a broken lamp")
        return agent_step(llm, "Settle it", [pay], chats=chats, name="payer").text

    before = time.time() * 1000
    handle = start(workflow)
    wait_for_questions()
    (question,) = runs.questions()
    assert (question["run"], question["asker"], question["asked"]) == ("w", "payer", "Settle it")
    assert question["facts"] == [{"name": "look", "text": "a broken lamp"}]
    assert before - 1 <= question["since"] <= time.time() * 1000
    given = runs.answer("w", question["id"], {"type": "approve"})
    assert (given["run"], given["call"]["arguments"]) == ("w", {"amount": 5})
    handle.get_result()
    assert runs.questions() == []


def test_without_the_file_with_messages(start, chats, tmp_path):
    start(lambda: agent_step(script("Hi"), "Go", [], chats=chats)).get_result()
    runs = Runs(str(tmp_path / "dbos.db"), str(tmp_path / "missing.db"))
    assert runs.get("w")["columns"][0][0]["trace"] == []
    assert not (tmp_path / "missing.db").exists()
    runs.close()


def test_what_an_agent_did():
    calls = [ToolCall(id=str(n), name="pay", arguments={}) for n in range(3)]
    reply = Message(role="assistant", content="Let me see", tool_calls=calls)
    reply.round = Round(waiting=[], started=[calls[1]])
    done = Message.tool(calls[0], "no", is_error=True)
    parts = trace([Message.user("Go"), reply, done])
    assert [(p["kind"], p.get("state"), p["text"]) for p in parts] == [
        ("asked", None, "Go"),
        ("said", None, "Let me see"),
        ("tool", "failed", "no"),
        ("tool", "started", ""),
        ("tool", "new", ""),
    ]


def test_values_as_text():
    assert show(None) == ""
    assert show({"é": {1}}) == '{\n  "é": [\n    1\n  ]\n}'
    assert show("x" * 5000).endswith("… (1,000 more characters)")
    assert show(object()).startswith('"<object')
    assert show("gAxle") == "gAxle"
    assert show("gASVBgAAAAAAAACMAmhplC4=") == "(only the workflow's own program can read this)"


def test_a_broken_file_is_not_left_open(tmp_path, monkeypatch):
    """Older SQLite versions notice it late, after DBOS opened the file."""
    monkeypatch.setattr("agentcrux_console.runs.DBOSClient", None)
    file = tmp_path / "workflows.db"
    file.write_text("this isn't a database, " * 100)
    with pytest.raises(DatabaseError, match="not a database"):
        Runs(str(file))
    file.unlink()


def test_a_database_that_cannot_be_reached_is_closed(url, monkeypatch):
    def fail(self):
        raise ConnectionError("no answer")

    closed = []
    destroy = DBOSClient.destroy
    monkeypatch.setattr(DBOSClient, "check_connection", fail)
    monkeypatch.setattr(DBOSClient, "destroy", lambda self: (closed.append(1), destroy(self)))
    with pytest.raises(ConnectionError):
        Runs(url)
    assert closed
