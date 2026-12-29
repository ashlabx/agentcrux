"""Chatting with a workflow that a program offers."""
# ruff: noqa: F401, F811

import json
import time

import pytest
from agentcrux import ConfigError, Message
from agentcrux.dbos import DBOS, DBOSClient, agent_step, offer
from sqlalchemy import text
from test_console import console, request, server, store
from test_dbos import call, chats, paid, pay, script, start, url, wait_for_questions


def until(check, seconds=15):
    end = time.monotonic() + seconds
    while not (found := check()):
        assert time.monotonic() < end, "this took too long"
        time.sleep(0.05)
    return found


def last(console, id, *states):
    """The last message of a chat, once its run is in one of these states."""

    def look():
        message = console.chat(id)["chat"]["messages"][-1]
        return message if message["state"] in states else None

    return until(look)


def test_a_chat_with_approval_and_a_follow_up(console, chats, pay, paid, start):
    seen = []

    @DBOS.workflow(name="expense")
    def expense(text, history=()):
        """Pays expenses back."""
        seen.append([(m.role, m.content) for m in history])
        llm = script("Taxi or meal?") if not history else script(call(), "Paid 5.")
        return agent_step(llm, [*history, Message.user(text)], [pay], chats=chats).text

    assert console.chat() == {"offers": [], "chats": [], "chat": None}
    offer(expense)
    (offered,) = console.chat()["offers"]
    assert (offered["project"], offered["name"]) == ("shop", "expense")
    assert offered["about"] == "Pays expenses back."

    id = console.say("shop", "expense", " 5 dollars ")["id"]
    assert last(console, id, "finished")["reply"] == "Taxi or meal?"
    assert console.say("shop", "expense", "Taxi", id)["id"] == id
    message = last(console, id, "waiting")
    assert message["steps"] == [{"name": "agent", "state": "waiting"}]
    with pytest.raises(ConfigError, match="still being worked on"):
        console.say("shop", "expense", "Hello?", id)
    (question,) = console.overview()["questions"]
    assert question["run"] == message["run"]
    assert (question["asked"], question["said"]) == ("Taxi", "")  # not the "Taxi or meal?"
    console.answer("shop", question["workflow_id"], question["id"], {"type": "approve"})
    assert last(console, id, "finished")["reply"] == "Paid 5."
    assert paid == [5]
    assert seen[0] == [] and seen[-1] == [("user", "5 dollars"), ("assistant", "Taxi or meal?")]

    (chat,) = console.chat()["chats"]
    assert (chat["id"], chat["title"], chat["workflow"]) == (id, "5 dollars", "expense")
    assert [m["text"] for m in console.chat(id)["chat"]["messages"]] == ["5 dollars", "Taxi"]
    names = {run["name"] for run in console.runs()["runs"]}
    assert names == {"expense"}  # and not the one that keeps the offer


def test_failed_runs_are_left_out_of_what_the_agent_sees(console, start):
    @DBOS.workflow(name="fragile")
    def fragile(text, history=()):
        if text == "fail":
            raise ValueError("no <b>luck</b>")
        return f"{len(history)} before"

    offer(fragile)
    id = console.say("shop", "fragile", "fail")["id"]
    assert last(console, id, "failed")["error"] == "ValueError: no <b>luck</b>"
    console.say("shop", "fragile", "again", id)
    assert last(console, id, "finished")["reply"] == "0 before"


def test_while_the_program_is_not_running(console, start, url, monkeypatch):
    @DBOS.workflow(name="echo")
    def echo(text):
        return text

    offer(echo)
    DBOS.destroy(workflow_completion_timeout_sec=0)
    id = console.say("shop", "echo", "Hello")["id"]
    message = console.chat(id)["chat"]["messages"][-1]
    assert (message["state"], message["queued"], message["late"]) == ("unfinished", True, False)
    monkeypatch.setattr("agentcrux_console.console._LATE", 0)
    assert console.chat(id)["chat"]["messages"][-1]["late"]
    console.cancel("shop", message["run"])
    assert console.chat(id)["chat"]["messages"][-1]["state"] == "cancelled"
    with pytest.raises(ConfigError, match="started already"):
        console.cancel("shop", message["run"])
    console.say("shop", "echo", "Hello again", id)
    config = {"name": "test-app", "system_database_url": url, "log_level": "CRITICAL"}
    DBOS(config={**config, "run_admin_server": False})
    DBOS.launch()
    assert last(console, id, "finished")["reply"] == "Hello again"


def test_a_run_that_goes_on_after_a_restart(console, chats, pay, start, url):
    """DBOS queues it again for a moment. It isn't new, and still waits for an answer."""

    @DBOS.workflow(name="expense")
    def expense(text):
        return agent_step(script(call(), "Paid 5."), text, [pay], chats=chats).text

    offer(expense)
    id = console.say("shop", "expense", "5 dollars")["id"]
    run = last(console, id, "waiting")["run"]
    client = DBOSClient(system_database_url=url)
    with client._sys_db.engine.begin() as db:
        db.execute(text("UPDATE workflow_status SET status = 'ENQUEUED', queue_name = 'none'"))
    message = console.chat(id)["chat"]["messages"][-1]
    assert (message["state"], message["queued"], message["late"]) == ("waiting", False, False)
    with pytest.raises(ConfigError, match="started already"):
        console.cancel("shop", run)
    with client._sys_db.engine.begin() as db:
        db.execute(text("UPDATE workflow_status SET status = 'PENDING'"))
    client.destroy()
    (question,) = console.overview()["questions"]
    console.answer("shop", question["workflow_id"], question["id"], {"type": "approve"})
    assert last(console, id, "finished")["reply"] == "Paid 5."


def test_the_workflows_of_a_project(console, start):
    @DBOS.workflow(name="trip")
    def trip(text):
        """Plans a trip."""
        return text

    @DBOS.workflow(name="refund")
    def refund(text):
        return text

    @DBOS.workflow(name="nightly")
    def nightly():
        return DBOS.start_workflow(refund, "a child, not started by itself").get_result()

    assert console.workflows() == {"shop": []}
    offer(trip, refund)
    DBOS.start_workflow(nightly).get_result()
    found = console.workflows()["shop"]
    assert [(w["name"], w["about"], w["offered"], bool(w["last"])) for w in found] == [
        ("trip", "Plans a trip.", True, False),
        ("refund", "", True, False),
        ("nightly", "", False, True),
    ]


def test_what_is_refused(server, start):
    @DBOS.workflow(name="open")
    def open_(text):
        return text

    @DBOS.workflow(name="closed")
    def closed(text):
        return text

    offer(open_)

    def say(**data):
        data = {"project": "shop", "workflow": "open", "text": "Hi", **data}
        status, body, _ = request(server, "POST", "/api/say", json.dumps(data))
        return status, json.loads(body)

    for wrong in (
        {"workflow": "closed"},
        {"project": "nope"},
        {"text": "  "},
        {"text": 5},
    ):
        assert say(**wrong)[0] == 400
    assert DBOS.list_workflows(name=["open", "closed"]) == []
    assert server.console.store.chats() == []
    status, _, _ = request(server, "POST", "/api/say", "{}", X_Agentcrux_Secret="wrong")
    assert status == 403
    status, reply = say()
    assert status == 200
    last(server.console, reply["id"], "finished")
    status, body, _ = request(server, "GET", f"/api/chat?id={reply['id']}")
    assert (status, json.loads(body)["chat"]["messages"][0]["reply"]) == (200, "Hi")
    assert json.loads(request(server, "GET", "/api/chat?id=nope")[1])["chat"] is None
