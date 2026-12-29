"""Agents in DBOS workflows. The kill test runs workflow_app.py, and really kills it."""

import contextlib
import pickle
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from dbos import DBOS, DBOSClient, SetWorkflowID
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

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
    ToolCall,
    ToolRoundLimitError,
    get_conversation_provider,
    run_tools,
    tool,
)
from agentcrux.dbos import MARK, OFFER, agent_step, answer, offer, open_questions, run_once, serve
from agentcrux.llm import MockLLMProvider
from agentcrux.metrics import InMemoryMetricsProvider
from agentcrux.observability.otel_provider import OtelObservabilityProvider

APP = Path(__file__).with_name("workflow_app.py")


class Answer(BaseModel):
    amount: int


@pytest.fixture
def url(tmp_path):
    return f"sqlite:///{(tmp_path / 'dbos.db').as_posix()}"


@pytest.fixture
def start(url):
    """Runs a function as a workflow, and returns its handle."""
    DBOS(
        config={
            "name": "test-app",
            "system_database_url": url,
            "log_level": "CRITICAL",
            "run_admin_server": False,
        }
    )
    DBOS.launch()

    def start(function, id="w"):
        with SetWorkflowID(id):
            return DBOS.start_workflow(DBOS.workflow(name=id)(function))

    yield start
    # Python doesn't exit while a workflow waits, so a test that failed mustn't leave one.
    end = time.monotonic() + 5
    while (left := open_questions()) and time.monotonic() < end:
        for question in left:
            with contextlib.suppress(Exception):
                answer(question, Reject("the test is over"))
        time.sleep(0.05)
    DBOS.destroy(destroy_registry=True, workflow_completion_timeout_sec=0)


@pytest.fixture
def chats(tmp_path):
    return get_conversation_provider(ConversationsLayerConfig(path=tmp_path / "chats.db"))


@pytest.fixture
def paid():
    return []


@pytest.fixture
def pay(paid):
    @tool(needs_approval=True)
    def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return f"paid {amount}"

    return pay


def call(id="1", **arguments):
    return ToolCall(id=id, name="pay", arguments=arguments or {"amount": 5})


def script(*replies):
    return MockLLMProvider(replies=replies)


def wait_for_questions(count=1, **options):
    end = time.monotonic() + 20
    while len(found := open_questions(**options)) != count:
        assert time.monotonic() < end, f"{len(found)} questions, not {count}"
        time.sleep(0.01)
    return found


# --- crashes


def test_being_killed_anywhere_does_nothing_twice(tmp_path):
    def run(folder, *kill_at):
        command = [sys.executable, str(APP), str(folder), *map(str, kill_at)]
        return subprocess.run(command, capture_output=True, text=True, timeout=120)

    def kill_and_restart(point):
        folder = tmp_path / str(point)
        folder.mkdir()
        killed = run(folder, point).returncode == 9
        after = run(folder)
        assert after.returncode == 0, after.stderr
        done = sorted((folder / "done").read_text().split())
        return killed, done, after.stdout.split()

    with ThreadPoolExecutor(4) as pool:
        outcomes = list(pool.map(kill_and_restart, range(1, 15)))
    assert [killed for killed, *_ in outcomes] == [True] * 13 + [False]  # so that's all points
    assert all(done == ["email", "refund"] for _, done, _ in outcomes)
    assert all(printed[:2] == ["sent", "Done"] for *_, printed in outcomes)
    asked = [printed[2:] for *_, printed in outcomes]
    assert ["refund"] in asked and ["email"] in asked and [] in asked


def test_messages_that_did_not_outlast_a_crash(start, tmp_path):
    chats = get_conversation_provider(ConversationsLayerConfig(provider="in_memory"))
    lost = []

    def save(chat, messages, save=chats.save):
        save(chat, messages)
        if not lost:
            lost.append(chats.delete(chat.id))

    chats.save = save
    with pytest.raises(ConfigError, match="saves to disk"):
        start(lambda: agent_step(script("Hi"), "Go", [], chats=chats)).get_result()


def test_the_answer_was_saved_but_the_step_was_not(start, chats):
    def workflow():
        with_schema = {"chats": chats, "output_schema": Answer}
        return agent_step(script(), "Go", [], **with_schema)

    chat = chats.load("w/agent-1")
    chats.save(chat, [Message.user("Go"), Message(role="assistant", content='{"amount": 3}')])
    result = start(workflow).get_result()
    assert result.output == Answer(amount=3)
    assert (result.cost, result.usage.input_tokens) == (None, 0)


# --- agents


def test_an_agent_answers(start, chats):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}

    def workflow():
        run = agent_step(script('{"n": 1}'), "Go", [], chats=chats, output_schema=schema)
        return run.output, run.usage.output_tokens > 0, run.conversation_id

    output, counted, id = start(workflow).get_result()
    assert (output, counted, id) == ({"n": 1}, True, "w/agent-1")
    assert [m.content for m in chats.load(id).messages] == ["Go", '{"n": 1}']


def test_two_agents_with_one_name_have_their_own_chats(start, chats):
    def workflow():
        return [agent_step(script(text), "Go", [], chats=chats).text for text in ("a", "b")]

    assert start(workflow).get_result() == ["a", "b"]


@pytest.mark.parametrize(
    ("decision", "paid_after", "text"),
    [
        (True, [5], "paid 5"),
        (False, [], "declined"),
        (Edit({"amount": 6}), [6], "paid 6"),
        (Reject("too much"), [], "too much"),
        (Respond("done by hand"), [], "done by hand"),
    ],
)
def test_a_person_approves(start, chats, pay, paid, decision, paid_after, text):
    llm = script(call(), "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats, name="payer"))
    (question,) = wait_for_questions()
    assert (question.workflow_id, question.asker) == ("w", "payer")
    assert question.call == call()
    assert paid == []
    answer(question, decision)
    result = handle.get_result()
    assert (result.text, paid) == ("Done", paid_after)
    assert text in chats.load(result.conversation_id).messages[2].content
    assert open_questions() == []


def test_an_answer_given_twice_does_not_approve_the_next_call(start, chats, pay, paid):
    # Some models give every call the same id.
    llm = script(call("1"), call("1", amount=900), "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats))
    (first,) = wait_for_questions()
    answer(first, True)
    answer(first, True)
    while (second := wait_for_questions()[0]).id == first.id:
        pass
    answer(first, True)
    time.sleep(0.3)
    assert open_questions("w") == [second] and paid == [5]
    answer(second, False)
    assert handle.get_result().text == "Done"
    assert paid == [5]


def test_several_questions_are_answered_in_any_order(start, chats, pay, paid):
    llm = script([call("1", amount=1), call("2", amount=2)], "Done")
    handle = start(lambda: agent_step(llm, "Go", [pay], chats=chats))
    first, second = wait_for_questions(2)
    answer(second, True)
    answer(first, False)
    handle.get_result()
    assert paid == [2]


def test_approve_decides_without_a_person(start, chats, pay, paid):
    llm = script(call(), "Done")
    options = {"chats": chats, "approve": lambda call: True}
    assert start(lambda: agent_step(llm, "Go", [pay], **options)).get_result().text == "Done"
    assert paid == [5]


def test_answers_from_another_program(start, url, chats, pay, paid):
    handle = start(lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats))
    client = DBOSClient(system_database_url=url)
    try:
        (question,) = wait_for_questions(client=client)
        assert open_questions("another", client=client) == []
        answer(question, True, client=client)
        assert handle.get_result().text == "Done"
    finally:
        client.destroy()


def test_a_question_stays_open_while_the_workflow_is_queued_again(start, chats, pay):
    handle = start(lambda: agent_step(script(call(), "Done"), "Go", [pay], chats=chats))
    found = wait_for_questions()
    listed = []

    class Client:
        def list_workflows(self, *, status, **options):
            listed.extend(status)
            return DBOS.list_workflows(status=status, **options)

        get_event = DBOS.get_event

    assert open_questions(client=Client()) == found
    assert listed == ["PENDING", "ENQUEUED"]
    answer(*found, True)
    handle.get_result()  # Python can't exit while a workflow waits


class Failing(MockLLMProvider):
    def __init__(self, *errors, **options):
        super().__init__(**options)
        self.errors = list(errors)

    def call(self, request):
        if self.errors:
            raise self.errors.pop(0)
        return super().call(request)


def test_it_tries_again_when_the_model_is_unavailable(start, chats, paid, pay):
    class Later(Failing):
        def call(self, request):
            if request.messages[-1].role == "tool":
                return super().call(request)
            return MockLLMProvider(replies=[call()]).call(request)

    llm = Later(LLMUnavailableError("busy"), replies=["Done"])
    options = {"chats": chats, "approve": lambda call: True}
    assert start(lambda: agent_step(llm, "Go", [pay], **options)).get_result().text == "Done"
    assert paid == [5]


def test_other_errors_end_the_workflow(start, chats, pay):
    llm = Failing(LLMRequestError("bad key"))
    with pytest.raises(LLMRequestError, match="bad key"):
        start(lambda: agent_step(llm, "Go", [], chats=chats), "a").get_result()

    options = {"chats": chats, "max_rounds": 1}
    with pytest.raises(ToolRoundLimitError):
        start(lambda: agent_step(script(call()), "Go", [pay], **options), "b").get_result()
    with pytest.raises(ToolRoundLimitError, match="after 1 rounds"):  # as stored
        DBOS.retrieve_workflow("b").get_result()


def test_errors_can_be_stored():
    conflict = pickle.loads(pickle.dumps(ConversationConflictError("trip")))
    assert str(conflict) == "conversation 'trip' has changed since it was loaded"


def test_wrong_use(start, chats):
    with pytest.raises(ConfigError, match="from a DBOS workflow"):
        agent_step(script("Hi"), "Go", [], chats=chats)
    with pytest.raises(ConfigError, match="save"):
        agent_step(script("Hi"), "Go", [], chats=chats, save=print)

    def workflow():
        return DBOS.run_step({}, lambda: agent_step(script("Hi"), "Go", [], chats=chats))

    with pytest.raises(ConfigError, match="not from a step"):
        start(workflow).get_result()


# --- steps


@pytest.fixture
def interrupted(start, monkeypatch):
    """Runs a run_once() function in a workflow whose program stopped after `start`."""

    def interrupted(function, *arguments):
        run_step = DBOS.run_step
        once = []

        def as_after_a_crash(options, step, *args):
            if options["name"].endswith(".start") and not once:
                once.append(1)
                return run_step(
                    options, lambda: {MARK: "step"}
                )  # on record, but not from this program
            return run_step(options, step, *args)

        monkeypatch.setattr(DBOS, "run_step", as_after_a_crash)
        return start(lambda: function(*arguments))

    return interrupted


@pytest.fixture
def send(paid):
    @run_once
    def send(amount, to="me"):
        """Send money."""
        paid.append(amount)
        return f"sent {amount}"

    return send


def test_a_step_runs(start, send, paid):
    assert start(lambda: send(5)).get_result() == "sent 5"
    assert send(6) == "sent 6"  # outside a workflow it's a plain function
    assert paid == [5, 6]
    assert (send.__name__, send.__doc__) == ("send", "Send money.")
    names = [step["function_name"] for step in DBOS.list_workflow_steps("w")]
    assert names == ["send.start", "send"]


@pytest.mark.parametrize(
    ("decision", "result", "paid_after"),
    [(RUN_AGAIN, "sent 5", [5]), (Respond("it went out"), "it went out", [])],
)
def test_an_interrupted_step_asks(interrupted, send, paid, decision, result, paid_after):
    handle = interrupted(send, 5)
    (question,) = wait_for_questions()
    assert question.asker == question.call.name == "send"
    assert question.call.arguments == {"amount": 5}
    assert question.call.interrupted and paid == []
    answer(question, decision)
    assert (handle.get_result(), paid) == (result, paid_after)


@pytest.mark.parametrize(
    ("decision", "message"), [(Reject("not needed"), "not needed"), (False, "send was declined")]
)
def test_an_interrupted_step_is_declined(interrupted, send, paid, decision, message):
    handle = interrupted(send, 5)
    answer(*wait_for_questions(), decision)
    with pytest.raises(ToolBlocked, match=message):
        handle.get_result()
    assert paid == []


def test_answers_that_would_be_unsafe_or_mean_nothing(interrupted, send):
    handle = interrupted(send, 5)
    (question,) = wait_for_questions()
    for decision in (True, Edit({"amount": 1})):
        with pytest.raises(ConfigError, match="may have run already"):
            answer(question, decision)
    with pytest.raises(ConfigError, match="LATER"):
        answer(question, LATER)
    answer(question, RUN_AGAIN)
    handle.get_result()


def test_an_error_in_a_step_is_not_an_interruption(start):
    @run_once
    def broken():
        raise ValueError("no such account")

    with pytest.raises(ValueError, match="no such account"):
        start(broken).get_result()


def test_async_functions_are_refused():
    async def send():
        pass

    with pytest.raises(ConfigError, match="async"):
        run_once(send)


# --- the rest


def test_the_example(tmp_path):
    example = APP.parent.parent / "examples" / "refund_workflow.py"

    def run(*arguments, typed=""):
        command = [sys.executable, str(example), *arguments]
        return subprocess.run(
            command, cwd=tmp_path, input=typed, capture_output=True, text=True, timeout=120
        )

    assert run("crash").stdout.splitlines()[-1] == "Refunding 19.9 for order 42"
    after = run(typed="It went through\n")
    assert after.returncode == 0, after.stderr
    assert "may have run already" in after.stdout
    assert "Checking" not in after.stdout and "Refunding" not in after.stdout
    assert after.stdout.splitlines()[-1] == "Done: I refunded 19.90 for order 42."


@pytest.mark.parametrize("approved", [True, False])
def test_the_example_with_a_team(tmp_path, approved):
    example = APP.parent.parent / "examples" / "team_workflow.py"
    command = [sys.executable, str(example)]
    pipe = subprocess.PIPE
    options = {"cwd": tmp_path, "stdin": pipe, "stdout": pipe, "stderr": subprocess.STDOUT}
    file = tmp_path / "workflows.db"

    def wait_until_asked(client):
        end = time.monotonic() + 60
        while time.monotonic() < end:
            with contextlib.suppress(Exception):  # the program is still making its tables
                if found := open_questions(client=client):
                    return found
            time.sleep(0.1)
        raise AssertionError("the example asked nothing")

    first = subprocess.Popen(command, text=True, **options)
    try:
        while not file.exists():
            time.sleep(0.05)
        client = DBOSClient(system_database_url=f"sqlite:///{file}")
        wait_until_asked(client)
        client.destroy()
    finally:
        first.kill()  # while it waits: the next one goes on from here
        first.communicate()
    second = subprocess.Popen(command, text=True, **options)
    try:
        said = second.communicate("y\n" if approved else "n\n", timeout=60)[0]
    finally:
        second.kill()
    assert second.returncode == 0, said
    assert said.count("Refunding 39.9 for order 42") == approved
    assert said.count("Email:") == 1 and "Friday" in said


def test_spans_say_which_workflow_they_belong_to(start, chats, pay):
    exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))
    telemetry = {
        "observability": OtelObservabilityProvider(tracer_provider=tracer_provider),
        "metrics": InMemoryMetricsProvider(),
    }
    llm = MockLLMProvider(replies=[call(), "Done"], **telemetry)
    options = {"chats": chats, "approve": lambda call: True, "name": "payer", **telemetry}
    start(lambda: agent_step(llm, "Go", [pay], **options)).get_result()
    run_tools(MockLLMProvider(**telemetry), "Hi", [], **telemetry)  # outside a workflow
    spans = exporter.get_finished_spans()
    inside = [(s.name, s.attributes.get("workflow"), s.attributes.get("step")) for s in spans]
    names = ["llm.call", "tool.call", "llm.call", "agent.run"]
    outside = [("llm.call", None, None), ("agent.run", None, None)]
    assert inside == [(name, "w", "payer") for name in names] + outside
    assert "payer" not in str(telemetry["metrics"].snapshot())  # each id would be a new series


def from_outside(url, text, name, id, **more):
    """As the console does it, from another program."""
    client = DBOSClient(system_database_url=url)
    options = {"queue_name": OFFER, "workflow_name": name, "workflow_id": id}
    result = client.enqueue(options, text, **more).get_result()
    client.destroy()
    return result


def test_offering_workflows_for_a_chat(start, url):
    @DBOS.workflow()
    def shout(text, history=()):
        """Say it louder.

        More about it.
        """
        return " ".join([*(m.content for m in history), text.upper()])

    @DBOS.workflow(name="other")
    def plain(text):
        return text

    name = shout.dbos_function_name
    version = DBOS.application_version
    offer(shout, plain)
    offer(shout, plain)  # as after a restart
    (recorded,) = DBOS.list_workflows(name=OFFER)
    assert recorded.output == [
        {"name": name, "about": "Say it louder.", "history": True},
        {"name": "other", "about": "", "history": False},
    ]
    assert from_outside(url, "hi", name, "a") == "HI"
    assert from_outside(url, "hi", name, "b", history=[Message.user("earlier")]) == "earlier HI"
    assert from_outside(url, "hi", "other", "c") == "hi"
    offer(plain)
    assert len(DBOS.list_workflows(name=OFFER)) == 2
    assert DBOS.application_version == version


def test_serving_until_ctrl_c(start, monkeypatch, capsys):
    """Also when the signal arrives in another thread, which doesn't wake the main one."""

    @DBOS.workflow(name="echo")
    def echo(text):
        return text

    def offer_and_interrupt(*workflows):
        offer(*workflows)
        threading.Timer(0.5, signal.raise_signal, [signal.SIGINT]).start()

    monkeypatch.setattr("agentcrux.dbos.offer", offer_and_interrupt)
    # A shell lets programs that it starts in the background ignore Ctrl-C.
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        serve(echo)
    finally:
        signal.signal(signal.SIGINT, before)
    assert capsys.readouterr().out.endswith("Stopping.\n")
    assert len(DBOS.list_workflows(name=OFFER)) == 1


def test_what_can_not_be_offered(start):
    with pytest.raises(ConfigError, match="isn't a DBOS workflow"):
        offer(lambda text: text)
    for function in (lambda: 1, lambda text, more: 1):
        with pytest.raises(ConfigError, match="one argument"):
            offer(DBOS.workflow(name=f"bad{function.__code__.co_argcount}")(function))


def test_importing_does_not_change_the_version_of_a_program(tmp_path):
    """DBOS only goes on with workflows of the same version."""
    code = """
from dbos import DBOS
{}
config = {{"name": "app", "system_database_url": "sqlite:///{}.db", "run_admin_server": False}}
DBOS(config={{**config, "log_level": "ERROR"}})
@DBOS.workflow()
def w(): ...
DBOS.launch()
print(DBOS.application_version)
DBOS.destroy()
"""
    versions = {
        subprocess.run(
            [sys.executable, "-c", code.format(line, name)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for name, line in (("a", ""), ("b", "import agentcrux.dbos"))
    }
    assert len(versions) == 1 and versions != {""}


def test_without_the_extra():
    code = (
        "import sys; sys.modules['dbos'] = None\n"
        "import agentcrux as a\n"
        "try: import agentcrux.dbos\n"
        "except a.MissingDependencyError as e: print(e)\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert 'pip install "agentcrux[dbos]"' in result.stdout, result.stderr
