"""Runs that go on after a crash. Shared tests run against all four versions of run_tools()."""

import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from test_tools import RUNNERS, call, results, script

from agentcrux import (
    LATER,
    RUN_AGAIN,
    ConfigError,
    ConversationConflictError,
    ConversationsLayerConfig,
    Edit,
    LLMRequestError,
    LLMUnavailableError,
    Message,
    Reject,
    Respond,
    ToolBlocked,
    agent_tool,
    current_call,
    get_conversation_provider,
    stream_tools,
    tool,
)


class Crash(BaseException):
    """Stands for the program being killed."""


@pytest.fixture(params=RUNNERS)
def run(request):
    return RUNNERS[request.param]


@pytest.fixture(params=["sqlite", "in_memory"])
def chats(request, tmp_path):
    return get_conversation_provider(
        ConversationsLayerConfig(provider=request.param, path=tmp_path / "chats.db")
    )


class Saved:
    """Keeps what was saved, and crashes after save number `crash_at`."""

    def __init__(self, crash_at=None):
        self.all = []
        self.crash_at = crash_at

    def __call__(self, messages):
        self.all.append([message.model_copy(deep=True) for message in messages])
        if len(self.all) == self.crash_at:
            raise Crash

    @property
    def last(self):
        # What a storage gives back: some fields aren't saved.
        return [Message.model_validate_json(m.model_dump_json()) for m in self.all[-1]]


@pytest.fixture
def paid():
    return []


@pytest.fixture
def pay(paid):
    @tool
    def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return f"paid {amount}"

    return pay


@pytest.fixture
def looked():
    return []


@pytest.fixture
def look(looked):
    @tool(repeatable=True)
    def look() -> str:
        """Look."""
        looked.append(1)
        return "seen"

    return look


def wait_for_threads(others):
    """Wait until the tools' threads have ended. One still starting can't be joined."""
    end = time.monotonic() + 10
    while any(thread.daemon for thread in set(threading.enumerate()) - others):
        assert time.monotonic() < end, "a tool is still running"
        time.sleep(0.001)


def interrupt(run, tools, *calls, **options):
    """The messages saved by a program that was killed right after the tools began."""
    saved = Saved(crash_at=3)  # the question, the reply, the start
    with pytest.raises(Crash):
        run(script(list(calls)), "Go", tools, save=saved, **options)
    return saved.last


# --- what is saved


def test_every_step_is_saved(run, pay):
    saved = Saved()
    outcome = run(script(call("pay", amount=5), "Done"), "Go", [pay], save=saved)
    steps = [([m.role for m in messages], messages[-1].round) for messages in saved.all]
    assert [roles for roles, _ in steps] == [
        ["user"],
        ["user", "assistant"],
        ["user", "assistant"],
        ["user", "assistant", "tool"],
        ["user", "assistant", "tool", "assistant"],
    ]
    assert steps[1][1].started == []
    assert [c.name for c in steps[2][1].started] == ["pay"]
    assert saved.all[3][1].round is None
    assert saved.last == outcome.messages


def test_a_finished_tool_is_saved_while_others_still_run(run, pay):
    release = threading.Event()

    def slow():
        """Wait."""
        release.wait(20)

    class Release(Saved):
        def __call__(self, messages):
            super().__call__(messages)
            if messages[-1].role == "tool":
                release.set()

    saved = Release()
    run(script([call("slow"), call("pay", id="2", amount=5)], "ok"), "Go", [slow, pay], save=saved)
    assert [m.content for m in saved.all[3] if m.role == "tool"] == ["paid 5"]
    assert [c.name for c in saved.all[3][1].round.started] == ["slow"]
    assert [m.tool_call_id for m in saved.all[-1] if m.role == "tool"] == ["1", "2"]


def test_an_async_save():
    saved = []

    async def save(messages):
        await asyncio.sleep(0)
        saved.append(len(messages))

    assert RUNNERS["async"](script("Hi"), "Go", [], save=save).text == "Hi"
    assert saved == [1, 2]
    with pytest.raises(ConfigError, match="async"):
        RUNNERS["sync"](script("Hi"), "Go", [], save=save)


# --- going on


@pytest.mark.parametrize("parallel", [True, False])
def test_a_crash_at_any_save_never_pays_twice(run, pay, paid, look, looked, parallel):
    calls = [call("look"), call("pay", id="2", amount=5)]
    reference = run(script(calls, "Done"), "Go", [look, pay], parallel=parallel)
    crash_at = 0
    while True:
        crash_at += 1
        paid.clear()
        saved = Saved(crash_at)
        others = set(threading.enumerate())
        try:
            run(script(calls, "Done"), "Go", [look, pay], save=saved, parallel=parallel)
            break
        except Crash:
            wait_for_threads(others)  # a killed program would have none left
        messages = saved.last
        if crash_at == len(reference.messages) + 3:
            raise AssertionError("too many saves")
        if messages[-1].role == "assistant" and not messages[-1].tool_calls:
            assert paid == [5]
            continue
        asked = any(m.role == "assistant" for m in messages)
        llm = script("Done") if asked else script(calls, "Done")
        outcome = run(llm, messages, [look, pay], save=Saved(), parallel=parallel)
        if outcome.pending:  # it can't know, so it asks
            assert [c.name for c in outcome.pending] == ["pay"]
            again = RUN_AGAIN if paid == [] else Respond("paid 5")
            outcome = run(
                llm, outcome.messages, [look, pay], decisions={"2": again}, parallel=parallel
            )
        assert paid == [5], crash_at
        assert results(outcome) == results(reference), crash_at
    assert crash_at >= 6


def test_an_interrupted_call_waits_for_a_person(run, pay, paid):
    messages = interrupt(run, [pay], call("pay", amount=5))
    paid.clear()
    llm, saved = script(), Saved()
    outcome = run(llm, messages, [pay], save=saved)
    (pending,) = outcome.pending
    assert pending.interrupted and pending.arguments == {"amount": 5}
    assert (paid, llm.requests) == ([], [])
    assert saved.all == []  # the other program may still be at work


@pytest.mark.parametrize("answer", [True, LATER, Edit({"amount": 6})])
def test_an_approval_from_before_does_not_run_it_again(run, pay, paid, answer):
    messages = interrupt(run, [pay], call("pay", amount=5))
    paid.clear()
    assert run(script(), messages, [pay], decisions={"1": answer}).pending
    assert paid == []


def test_approve_is_not_asked_about_an_interrupted_call(run, paid):
    @tool(needs_approval=True)
    def pay(amount: int):
        """Pay."""
        paid.append(amount)

    messages = interrupt(run, [pay], call("pay", amount=5), approve=lambda call: True)
    paid.clear()
    assert run(script(), messages, [pay], approve=lambda call: True).pending
    assert paid == []


@pytest.mark.parametrize(
    ("answer", "text", "ran"),
    [
        (RUN_AGAIN, "paid 5", [5]),
        (Respond("It went through"), "It went through", []),
        (
            Reject("Leave it"),
            "The user declined this call: Leave it\n"
            "It was interrupted earlier, and may have run then.",
            [],
        ),
    ],
)
def test_a_person_can_settle_it(run, pay, paid, answer, text, ran):
    messages = interrupt(run, [pay], call("pay", amount=5))
    paid.clear()
    outcome = run(script("ok"), messages, [pay], decisions={"1": answer})
    assert (results(outcome)[0][0], paid) == (text, ran)
    assert outcome.text == "ok" and outcome.pending == []


def test_a_repeatable_tool_just_runs_again(run, look, looked):
    messages = interrupt(run, [look], call("look"))
    looked.clear()
    assert results(run(script("ok"), messages, [look])) == [("seen", False)]
    assert looked == [1]


def test_what_a_person_changed_is_kept(run, look):
    seen = []

    @tool(needs_approval=True, repeatable=True)
    def send(to: str):
        """Send."""
        seen.append(to)

    messages = interrupt(
        run, [send], call("send", to="sam"), approve=lambda call: Edit({"to": "ana"})
    )
    seen.clear()
    outcome = run(script("ok"), messages, [send], approve=lambda call: False)
    assert seen == ["ana"]
    assert '{"to":"ana"}' in results(outcome)[0][0]


def test_before_still_checks_a_call_that_runs_again(run, pay, paid):
    def add(call):
        return {"amount": call.arguments["amount"] + 1}

    def block(call):
        raise ToolBlocked("closed")

    messages = interrupt(run, [pay], call("pay", amount=5), before=add)
    for before, expected in ((add, "paid 6"), (block, "blocked: closed")):
        paid.clear()
        outcome = run(script("ok"), messages, [pay], before=before, decisions={"1": RUN_AGAIN})
        assert expected in results(outcome)[0][0]
    assert paid == [] and "may have run then" in results(outcome)[0][0]
    # Without the hook the call would be another one, so what was approved is run.
    run(script("ok"), messages, [pay], decisions={"1": RUN_AGAIN})
    assert paid == [6]


def test_a_tool_that_is_gone(run, pay, look):
    messages = interrupt(run, [pay], call("pay", amount=5))
    assert run(script(), messages, [look]).pending
    outcome = run(script("ok"), messages, [look], decisions={"1": RUN_AGAIN})
    assert "no tool named 'pay'" in results(outcome)[0][0]


def test_an_answer_that_arrives_twice_is_ignored(run, pay, paid):
    saved = Saved(crash_at=4)  # right after the result
    with pytest.raises(Crash):
        run(script(call("pay", amount=5)), "Go", [pay], save=saved)
    outcome = run(script("ok"), saved.last, [pay], decisions={"1": RUN_AGAIN})
    assert paid == [5] and outcome.text == "ok"
    with pytest.raises(ConfigError, match="no call is waiting"):
        run(script("ok"), outcome.messages, [pay], decisions={"1": RUN_AGAIN})


def test_a_failing_model_loses_nothing(run, pay, paid):
    saved = Saved()
    llm = script(call("pay", amount=5), LLMUnavailableError("overloaded"))
    with pytest.raises(LLMUnavailableError):
        run(llm, "Go", [pay], save=saved)
    outcome = run(script("Done"), saved.last, [pay], save=saved)
    assert (outcome.text, paid) == ("Done", [5])


def test_nothing_can_be_added_to_an_unfinished_round(run, pay):
    messages = interrupt(run, [pay], call("pay", amount=5))
    with pytest.raises(LLMRequestError, match="unfinished"):
        run(script("ok"), [*messages, Message.user("Hello?")], [pay])


def test_a_failing_after_hook_does_not_lose_other_results(run, pay, look):
    def after(call, result):
        if call.name == "look":
            raise RuntimeError("bug")

    saved = Saved()
    with pytest.raises(RuntimeError, match="bug"):
        run(
            script([call("look"), call("pay", id="2", amount=5)]),
            "Go",
            [look, pay],
            after=after,
            save=saved,
        )
    assert [m.content for m in saved.last if m.role == "tool"] == ["paid 5"]


def test_a_stream_that_is_not_read_on(pay, paid):
    saved = Saved()
    stream = stream_tools(script(call("pay", amount=5)), "Go", [pay], save=saved)
    assert next(stream).type == "tool_start"
    stream.close()
    assert paid == [] and saved.last[-1].round.started == []


def test_interrupted_agents(run):
    helper = agent_tool("helper", "Helps.", llm=script("42", "42"))
    messages = interrupt(run, [helper], call("helper", task="Go"))
    assert run(script(), messages, [helper]).pending
    again = agent_tool("helper", "Helps.", llm=script("42"), repeatable=True)
    assert results(run(script("ok"), messages, [again])) == [("42", False)]
    for option in ({"save": print}, {"decisions": {"1": True}}):
        with pytest.raises(ConfigError, match="main agent"):
            agent_tool("helper", "Helps.", llm=script("42"), **option)


def test_tools_know_their_call(run):
    ids = []

    @tool
    def pay():
        """Pay."""
        ids.append(current_call().id)

    messages = interrupt(run, [pay], call("pay", id="abc"))
    run(script("ok"), messages, [pay], decisions={"abc": RUN_AGAIN})
    assert set(ids) == {"abc"} and current_call() is None


# --- with saved chats


def test_two_programs_cannot_go_on_with_the_same_chat(run, chats, paid):
    @tool(needs_approval=True)
    def pay(amount: int):
        """Pay."""
        paid.append(amount)

    def go(chat, llm, messages, **options):
        return run(llm, messages, [pay], save=lambda m: chats.save(chat, m), **options)

    first = chats.load("a")
    go(first, script(call("pay", amount=5)), "Go", approve=lambda call: LATER)
    assert first.unfinished and [c.name for c in first.pending] == ["pay"]
    one, two = chats.load("a"), chats.load("a")
    options = {"approve": lambda call: LATER, "decisions": {"1": True}}
    go(one, script("Done"), one.messages, **options)
    with pytest.raises(ConversationConflictError):
        go(two, script("Done"), two.messages, **options)
    assert paid == [5]
    done = chats.load("a")
    assert not done.unfinished and done.pending == []


def test_a_late_second_program_does_not_disturb_the_first(chats, paid):
    second = []

    @tool
    def pay(amount: int):
        """Pay."""
        paid.append(amount)
        if len(paid) == 1:  # someone starts another program while this runs
            chat = chats.load("a")
            second.append(
                RUNNERS["sync"](
                    script(), chat.messages, [pay], save=lambda m: chats.save(chat, m)
                ).pending
            )

    chat = chats.load("a")
    outcome = RUNNERS["sync"](
        script(call("pay", amount=5), "Done"), "Go", [pay], save=lambda m: chats.save(chat, m)
    )
    assert outcome.text == "Done" and paid == [5]
    assert second[0][0].interrupted


def test_unfinished(chats):
    chat = chats.load("a")
    assert not chat.unfinished
    chats.save(chat, [Message.user("Hi")])
    assert chat.unfinished
    chats.save(chat, [*chat.messages, Message(role="assistant", content="Hi")])
    assert not chat.unfinished


def test_the_example(tmp_path):
    example = Path(__file__).parent.parent / "examples" / "survive_a_crash.py"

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

    crashed = start("crash")
    assert crashed.returncode == 1 and "Refunding" in crashed.stdout
    assert "may have run" in start().stdout
    settled = start("it went through").stdout
    assert "Refunding" not in settled and "Order 42 is refunded." in settled
