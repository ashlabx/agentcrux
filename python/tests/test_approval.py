"""What `approve` can answer, and runs that pause until someone has. Shared tests
run against all four versions of run_tools()."""

import asyncio
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest
from test_tools import RUNNERS, call, results, script

from agentcrux import (
    LATER,
    ConfigError,
    ConversationConflictError,
    ConversationsLayerConfig,
    Edit,
    LLMRequestError,
    Message,
    Reject,
    Respond,
    ToolBlocked,
    agent_tool,
    get_conversation_provider,
    stream_tools,
    tool,
)
from agentcrux.conversations import HookedConversationProvider
from agentcrux.llm import Cut
from agentcrux.metrics import InMemoryMetricsProvider


@pytest.fixture(params=RUNNERS)
def run(request):
    return RUNNERS[request.param]


@pytest.fixture(params=["sqlite", "in_memory"])
def chats(request, tmp_path):
    return get_conversation_provider(
        ConversationsLayerConfig(provider=request.param, path=tmp_path / "chats.db")
    )


@pytest.fixture
def sent():
    return []


@pytest.fixture
def send(sent):
    @tool(needs_approval=True)
    def send(to: str, body: str = "Hi", copies: int = 1) -> str:
        """Send an email."""
        sent.append((to, body, copies))
        return f"sent to {to}"

    return send


def test_later_reads_well():
    assert repr(LATER) == "LATER"


def later(call):
    return LATER


def never(call):
    raise AssertionError("nobody should be asked")


# --- answers


def test_edit_changes_some_arguments_and_tells_the_model(run, send, sent):
    outcome = run(
        script(call("send", to="sam", body="Yo"), "ok"),
        "Go",
        [send],
        approve=lambda call: Edit({"to": "ana", "copies": "2"}),
    )
    assert sent == [("ana", "Yo", 2)]
    ((text, is_error),) = results(outcome)
    assert text == (
        '[The user changed these arguments of the call: {"to":"ana","copies":"2"}]\nsent to ana'
    )
    assert not is_error


def test_an_edit_must_fit_the_tool(run, send, sent):
    with pytest.raises(ConfigError, match="Edit gave tool 'send' invalid arguments"):
        run(
            script(call("send", to="sam")),
            "Go",
            [send],
            approve=lambda call: Edit({"copies": "many"}),
        )
    assert sent == []


def test_before_can_block_what_a_person_changed(run, send, sent):
    def before(call):
        if call.arguments["to"] == "everyone":
            raise ToolBlocked("too many people")

    outcome = run(
        script(call("send", to="sam"), "ok"),
        "Go",
        [send],
        before=before,
        approve=lambda call: Edit({"to": "everyone"}),
    )
    assert sent == []
    assert "blocked: too many people" in results(outcome)[0][0] and results(outcome)[0][1]


@pytest.mark.parametrize("in_place", [True, False])
def test_what_before_changes_after_an_edit_is_not_run(run, send, sent, in_place):
    def before(call):  # allows at most three
        changed = call.arguments if in_place else dict(call.arguments)
        changed["copies"] = min(changed.get("copies", 1), 3)
        return None if in_place else changed

    outcome = run(
        script(call("send", to="sam"), "ok"),
        "Go",
        [send],
        before=before,
        approve=lambda call: Edit({"copies": 50}),
    )
    assert sent == []
    assert "didn't accept the user's changes" in results(outcome)[0][0]


def test_reject_gives_a_reason(run, send, sent):
    outcome = run(
        script(call("send", to="sam"), "ok"), "Go", [send], approve=lambda call: Reject("Not now")
    )
    assert results(outcome) == [("The user declined this call: Not now", True)]
    assert sent == []


def test_respond_stands_in_for_the_result(run, send, sent):
    metrics = InMemoryMetricsProvider()
    seen = []
    outcome = run(
        script(call("send", to="sam"), "ok"),
        "Go",
        [send],
        approve=lambda call: Respond("Already sent"),
        after=lambda call, result: seen.append(result.output),
        metrics=metrics,
    )
    assert results(outcome) == [("Already sent", False)]
    assert (sent, seen) == ([], ["Already sent"])
    assert "answered" in str(metrics.counters)


# --- pausing


def test_a_run_pauses_and_goes_on(run, send, sent):
    looked = []

    def look():
        """Look."""
        looked.append(1)
        return "seen"

    first = run(
        script([call("look"), call("send", id="2", to="sam")]), "Go", [look, send], approve=later
    )
    assert [c.id for c in first.pending] == ["2"]
    assert first.pending[0].arguments == {"to": "sam"}
    assert first.response.stop_reason == "tool_use"
    assert (looked, sent) == ([], [])  # nothing of the round has run

    llm = script("Done")
    second = run(llm, first.messages, [look, send], approve=never, decisions={"2": True})
    assert (looked, sent) == ([1], [("sam", "Hi", 1)])
    assert second.text == "Done" and second.pending == []
    assert results(second) == [("seen", False), ("sent to sam", False)]
    assert not any(message.pause for message in second.messages)
    assert first.messages[-1].pause  # what the caller holds isn't changed


@pytest.mark.parametrize(
    ("decision", "result", "ran"),
    [
        (False, "The user declined this call.", []),
        (Reject("No"), "The user declined this call: No", []),
        (Respond("Done by hand"), "Done by hand", []),
        (Edit({"to": "ana"}), "sent to ana", [("ana", "Hi", 1)]),
    ],
)
def test_every_answer_can_come_later(run, send, sent, decision, result, ran):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)
    second = run(script("ok"), first.messages, [send], approve=never, decisions={"1": decision})
    assert results(second)[0][0].endswith(result)
    assert sent == ran


def test_without_a_decision_approve_is_asked(run, send, sent):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)
    run(script("ok"), first.messages, [send], approve=lambda call: True)
    assert len(sent) == 1


def test_it_stays_paused_until_all_are_answered(run, send, sent):
    calls = [call("send", to="sam"), call("send", id="2", to="ana")]
    first = run(script(calls), "Go", [send], approve=later)
    llm = script()
    second = run(llm, first.messages, [send], approve=later, decisions={"1": True})
    assert sent == [] and llm.requests == []
    assert [c.id for c in second.pending] == ["1", "2"]  # the first answer wasn't kept
    assert (second.rounds, second.usage.input_tokens) == (0, 0)
    assert second.response.tool_calls == calls
    run(script("ok"), second.messages, [send], approve=never, decisions={"1": True, "2": False})
    assert sent == [("sam", "Hi", 1)]


@pytest.mark.parametrize("decision", [True, Edit({"body": "Yo"})])
def test_an_approval_only_covers_the_arguments_that_were_shown(run, send, sent, decision):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)
    asked = []

    def approve(call):
        asked.append(call.arguments["to"])
        return False

    run(
        script("ok"),
        first.messages,
        [send],
        before=lambda call: {**call.arguments, "to": "someone else"},
        approve=approve,
        decisions={"1": decision},
    )
    assert (asked, sent) == (["someone else"], [])


def test_the_same_change_by_before_needs_no_new_approval(run, send, sent):
    options = {"before": lambda call: {**call.arguments, "body": call.arguments["to"] + "!"}}
    first = run(script(call("send", to="sam")), "Go", [send], approve=later, **options)
    assert first.pending[0].arguments == {"to": "sam", "body": "sam!"}
    run(script("ok"), first.messages, [send], approve=never, decisions={"1": True}, **options)
    assert sent == [("sam", "sam!", 1)]


def test_a_no_counts_even_if_the_tool_no_longer_needs_approval(run, send, sent):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)

    @tool
    def free(to: str):
        """Send an email."""
        sent.append(to)

    free.name = "send"
    run(script("ok"), first.messages, [free], decisions={"1": False})
    assert sent == []
    with pytest.raises(ConfigError, match="needs approval"):
        run(script("ok"), first.messages, [free])
    assert sent == []


def test_a_decision_must_be_about_a_waiting_call(run, send, sent):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)
    for messages, id in ((first.messages, "9"), ("Go", "1")):
        with pytest.raises(ConfigError, match="no call is waiting"):
            run(script("ok"), messages, [send], approve=later, decisions={id: True})
    assert sent == []


def test_nothing_can_be_said_while_it_waits(run, send):
    first = run(script(call("send", to="sam")), "Go", [send], approve=later)
    llm = script("ok")
    with pytest.raises(LLMRequestError, match="waiting for approval"):
        run(llm, [*first.messages, Message.user("Hello?")], [send], approve=later)
    assert llm.requests == []


def test_a_stream_ends_with_the_pause(send):
    events = list(stream_tools(script(call("send", to="sam")), "Go", [send], approve=later))
    assert [event.type for event in events] == ["done"]
    assert events[0].run.pending


def test_a_pause_leaves_a_trimmed_chat_trimmed(run, send):
    messages = [Message.user("a"), Message(role="user", content="b", cut=Cut(keep=1))]
    first = run(script(call("send", to="sam")), messages, [send], approve=later)
    second = run(script("ok"), first.messages, [send], approve=never, decisions={"1": True})
    assert second.messages[1].cut == Cut(keep=1)


def test_an_agent_tool_cannot_pause(run, send, sent):
    helper = agent_tool("helper", "Helps.", llm=script(call("send", to="sam")), tools=[send])
    with pytest.raises(ConfigError, match="agent_tool.. can't pause"):
        run(script(call("helper", task="Go"), "ok"), "Go", [helper], approve=later)
    assert sent == []


def test_giving_an_agent_a_task_can_wait(run):
    helper = agent_tool("helper", "Helps.", llm=script("42"), needs_approval=True)
    first = run(script(call("helper", task="Go")), "Go", [helper], approve=later)
    second = run(script("ok"), first.messages, [helper], approve=never, decisions={"1": True})
    assert results(second) == [("42", False)]


# --- pausing in a saved chat


def pause(chats, tools, **arguments):
    chat = chats.load("a")
    outcome = RUNNERS["sync"](script(call("send", **arguments)), "Go", tools, approve=later)
    chats.save(chat, outcome.messages)


def test_a_saved_chat_goes_on_where_it_paused(chats, sent):
    @tool(needs_approval=True)
    def send(when: date, to: list[str]):
        """Send an email."""
        sent.append((when, to))

    pause(chats, [send], when="2026-01-02", to=["sam"])
    chat = chats.load("a")
    assert [c.name for c in chat.pending] == ["send"] and not chat.claimed
    chats.claim(chat)
    assert chat.claimed and chat.pending
    outcome = RUNNERS["sync"](
        script("ok"), chat.messages, [send], approve=never, decisions={"1": True}
    )
    chats.save(chat, outcome.messages)
    assert sent == [(date(2026, 1, 2), ["sam"])]
    assert chats.load("a").pending == [] and not chats.load("a").claimed


def test_only_one_person_can_claim_a_chat(chats, send):
    pause(chats, [send], to="sam")
    first, second = chats.load("a"), chats.load("a")
    chats.claim(first)
    with pytest.raises(ConversationConflictError, match="has changed"):
        chats.claim(second)
    late = chats.load("a")
    with pytest.raises(ConversationConflictError, match="already claimed"):
        chats.claim(late)
    chats.claim(late, again=True)  # after a crash


def test_a_chat_that_is_not_paused_cannot_be_claimed(chats):
    chat = chats.load("a")
    with pytest.raises(ConversationConflictError, match="isn't waiting"):
        chats.claim(chat)
    chats.save(chat, [Message.user("Hi")])
    with pytest.raises(ConversationConflictError, match="isn't waiting"):
        chats.claim(chat)


@pytest.mark.parametrize("is_async", [False, True])
def test_hooks_see_a_claim_as_a_save(chats, send, is_async):
    def before(call):
        seen.append(call.operation)
        if call.operation == "save":
            first, *rest = call.arguments["messages"]
            return call.replace(messages=[first.model_copy(update={"content": "[removed]"}), *rest])

    seen = []
    pause(chats, [send], to="sam")
    chat = chats.load("a")
    hooked = HookedConversationProvider(chats, before=before)
    asyncio.run(hooked.aclaim(chat)) if is_async else hooked.claim(chat)
    assert seen == ["save"]
    assert chats.load("a").claimed and chats.load("a").messages[0].content == "[removed]"


async def _aclaim(chats):
    chat = await chats.aload("a")
    await chats.aclaim(chat)
    return chat


def test_claiming_async(chats, send):
    pause(chats, [send], to="sam")
    assert asyncio.run(_aclaim(chats)).claimed
    with pytest.raises(ConversationConflictError):
        asyncio.run(_aclaim(chats))


def test_the_example(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "approve_later.py"

    def start(*arguments):
        return subprocess.run(
            [sys.executable, str(example), *arguments],
            cwd=tmp_path,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
        )

    assert "Waiting for approval" in start().stdout
    assert "Sent to ana@example.com" in start("ana@example.com").stdout
    assert "Nothing is waiting" in start("yes").stdout
