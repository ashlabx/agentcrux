"""Agents in DBOS workflows, so that a crash doesn't make them do things twice.
Needs the `dbos` extra. Experimental: names and behaviour may still change.

    @DBOS.workflow()
    def handle_refund(order):
        run = agent_step(llm, f"Refund order {order}", [find_payment, refund], chats=chats)
        send_email(run.text)

    @run_once
    def send_email(text): ...

DBOS (https://github.com/dbos-inc/dbos-transact-py) goes on with a workflow after a
crash, at the step that hadn't finished. That step runs again from its start, although
it may have done its work already. Here such work isn't repeated. The workflow waits,
and a person says what happened:

    for question in open_questions():
        answer(question, Respond("The refund went through"))
"""

import functools
import inspect
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ParamSpec, TypeVar, cast, overload

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from ._telemetry import workflow_step
from .conversations import ConversationProvider
from .errors import (
    ConfigError,
    ConversationConflictError,
    LLMUnavailableError,
    MissingDependencyError,
    ToolBlocked,
)
from .llm import LLMProvider, Message, ToolCall, Usage
from .tools import LATER, RUN_AGAIN, Decision, Edit, Reject, Respond, run_tools
from .tools.runner import Tools

try:
    from dbos import DBOS, DBOSClient
except ImportError as exc:
    raise MissingDependencyError(
        "agentcrux.dbos needs the 'dbos' extra: pip install \"agentcrux[dbos]\""
    ) from exc

P = ParamSpec("P")
R = TypeVar("R")

_EVENT = "agentcrux.questions"
MARK = "agentcrux"
"""In what the first half of each step leaves in DBOS, so that other programs can tell it apart."""
OFFER = "agentcrux.offer"
"""The workflow that leaves on record what offer() offers, and the queue for what is sent."""
_A_YEAR = 365 * 24 * 3600.0


@dataclass(frozen=True)
class AgentResult:
    """What agent_step() returns."""

    text: str
    output: Any
    """The parsed reply, when output_schema was given."""
    usage: Usage
    """Tokens used. Replies from before a crash aren't counted."""
    cost: float | None
    """Cost of the same replies, when the LLM config has `pricing`."""
    conversation_id: str
    """Where the agent's messages are, in `chats`."""


@dataclass(frozen=True)
class Question:
    """A workflow is waiting for someone to decide about this call."""

    id: str
    workflow_id: str
    asker: str
    """The name of the agent, or of the run_once() step."""
    call: ToolCall
    """If it was `interrupted`, it may have run already. Otherwise it needs approval."""


def agent_step(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    *,
    chats: ConversationProvider,
    name: str = "agent",
    **options: Any,
) -> AgentResult:
    """run_tools() for use in a DBOS workflow. Call it from the workflow, not from a step.

    After a crash the agent goes on where it was. If a tool may have run already, and
    isn't repeatable, the workflow waits for an answer(). It also waits when a tool needs
    approval, unless you pass `approve`.

    chats    where to keep the agent's messages. They must outlast a crash, so use one
             that saves to disk
    name     what to call the agent in DBOS and in questions

    The remaining arguments are the same as for run_tools(), except `save` and `decisions`.
    """
    if taken := {"save", "decisions"} & options.keys():
        raise ConfigError(f"agent_step() does this itself: {', '.join(sorted(taken))}")
    _check_in_workflow("agent_step()")
    schema = options.get("output_schema")
    options["approve"] = options.get("approve") or (lambda call: LATER)

    def start() -> dict[str, str]:
        id = f"{DBOS.workflow_id}/{name}-{DBOS.step_id}"
        chat = chats.load(id)
        if not chat.messages:
            first = [Message.user(messages)] if isinstance(messages, str) else list(messages)
            chats.save(chat, first)
        return {MARK: "agent", "conversation": id}

    def go_on(decisions: Mapping[str, Decision]) -> dict[str, Any]:
        chat = chats.load(id)
        if not chat.messages:
            raise ConfigError(
                f"conversation {id!r} is gone, so it isn't known what the agent did. "
                "Use a conversation provider that saves to disk"
            )
        if not chat.unfinished:  # it crashed after the answer was saved
            return {"text": chat.messages[-1].content}
        token = workflow_step.set((str(DBOS.workflow_id), name))
        try:
            run = run_tools(
                llm,
                chat.messages,
                tools,
                save=lambda messages: chats.save(chat, messages),
                decisions=decisions,
                **options,
            )
        finally:
            workflow_step.reset(token)
        return {
            "text": run.text,
            "usage": run.usage.model_dump(),
            "cost": run.cost,
            "questions": [
                _question(f"{DBOS.step_id}/{call.id}", name, call) for call in run.pending
            ],
        }

    id = DBOS.run_step({"name": f"{name}.start"}, start)["conversation"]
    decisions: dict[str, Decision] = {}
    usage: dict[str, int] = {}
    costs = []
    while True:
        done = DBOS.run_step(
            {
                "name": name,
                # Repeating it is safe, as it goes on from what was saved.
                "retries_allowed": True,
                "max_attempts": 4,
                "interval_seconds": 1,
                "should_retry": lambda error: isinstance(
                    error, LLMUnavailableError | ConversationConflictError
                ),
            },
            go_on,
            decisions,
        )
        for kind, count in done.get("usage", {}).items():
            usage[kind] = usage.get(kind, 0) + count
        if done.get("cost") is not None:
            costs.append(done["cost"])
        if not done.get("questions"):
            break
        decisions = _ask(done["questions"])
    return AgentResult(
        text=done["text"],
        output=_parse(done["text"], schema),
        usage=Usage(**usage),
        cost=sum(costs) if costs else None,
        conversation_id=id,
    )


@overload
def run_once(function: Callable[P, R], /) -> Callable[P, R]: ...
@overload
def run_once(*, needs_approval: bool = False) -> Callable[[Callable[P, R]], Callable[P, R]]: ...
def run_once(function: Any = None, /, *, needs_approval: bool = False) -> Any:
    """Make a function a DBOS step that is never repeated without asking.

    If the program stops while it runs, the workflow waits for an answer(). RUN_AGAIN
    runs it, Respond(text) uses the text as its result, and Reject(reason) or False
    raises ToolBlocked in the workflow.

    With @run_once(needs_approval=True) it also waits before it runs. True runs it,
    Edit(...) runs it with other arguments, and the other answers do the same as above.
    """
    if function is None:
        return lambda function: _run_once(function, needs_approval)
    return _run_once(function, needs_approval)


def _run_once(function: Callable[P, R], needs_approval: bool) -> Callable[P, R]:
    name = getattr(function, "__name__", type(function).__name__)
    if inspect.iscoroutinefunction(function):
        raise ConfigError(f"run_once() doesn't support async functions yet: {name}")

    def ask(args: Any, kwargs: Any, interrupted: bool) -> dict[str, Any]:
        arguments = inspect.signature(function).bind(*args, **kwargs).arguments
        shown = to_jsonable_python(dict(arguments), fallback=str)
        call = ToolCall(id="", name=name, arguments=shown, interrupted=interrupted)
        return {"question": _question(str(DBOS.step_id), name, call)}

    def blocked(decision: Decision) -> ToolBlocked:
        return ToolBlocked(
            decision.reason if isinstance(decision, Reject) else f"{name} was declined"
        )

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if needs_approval:
            asked = DBOS.run_step(
                {"name": f"{name}.approval"},
                lambda: {MARK: "approval", **ask(args, kwargs, False)},
            )
            (decision,) = _ask([asked["question"]]).values()
            if isinstance(decision, Respond):
                return decision.text
            if isinstance(decision, Edit):
                args, kwargs = (), decision.arguments
            elif decision is not True:
                raise blocked(decision)
        while True:
            # DBOS runs start() only if it isn't on record yet. If it is, and the step
            # itself isn't, then the program stopped in between.
            first_time = False

            def start() -> dict[str, str]:
                nonlocal first_time
                first_time = True
                return {MARK: "step"}

            def step() -> dict[str, Any]:
                if first_time:  # noqa: B023
                    return {"result": function(*args, **kwargs)}  # noqa: B023
                return ask(args, kwargs, True)  # noqa: B023

            DBOS.run_step({"name": f"{name}.start"}, start)
            done = DBOS.run_step({"name": name}, step)
            if "question" not in done:
                return done["result"]
            (decision,) = _ask([done["question"]]).values()
            if isinstance(decision, Respond):
                return decision.text
            if decision is not RUN_AGAIN:
                raise blocked(decision)

    return cast(Callable[P, R], wrapper)


def open_questions(
    workflow_id: str | None = None, *, client: DBOSClient | None = None
) -> list[Question]:
    """What workflows are waiting for, the oldest workflow first.

    workflow_id    only look at this one
    client         a DBOSClient, to ask from a program that doesn't run the workflows
    """
    source = client or DBOS
    running = source.list_workflows(
        workflow_ids=None if workflow_id is None else [workflow_id],
        status=["PENDING", "ENQUEUED"],  # after a restart it is queued for a moment
        load_input=False,
        load_output=False,
    )
    return [
        Question(
            id=item["id"],
            workflow_id=workflow.workflow_id,
            asker=item["asker"],
            call=ToolCall(**item["call"]),
        )
        for workflow in running
        for item in source.get_event(workflow.workflow_id, _EVENT, timeout_seconds=0) or []
    ]


def answer(question: Question, decision: Decision, *, client: DBOSClient | None = None) -> None:
    """Tell a workflow what to do about a call. Only the first answer counts.

    True, False, Edit, Reject and Respond are for calls that need approval. For one that
    was interrupted, use Respond to say what happened, RUN_AGAIN to run it, or Reject.
    """
    if decision is LATER:
        raise ConfigError("LATER isn't an answer. Leave the question open instead")
    if question.call.interrupted and (decision is True or isinstance(decision, Edit)):
        raise ConfigError(
            f"{question.call.name} may have run already. Answer with Respond(...) if it did, "
            "or RUN_AGAIN if it didn't"
        )
    (client or DBOS).send(question.workflow_id, _to_data(decision), question.id)


def offer(*workflows: Callable[..., Any]) -> list[dict[str, Any]]:
    """Let other programs start these workflows with a message, through the same database.

    Call it after DBOS.launch(), in a program that keeps running, such as a web server. A
    script can use serve() instead. A workflow gets the message as its first argument, and
    what it returns is the reply. If it has a `history` parameter, that gets the earlier
    messages of the chat, as a list of Message.

    Another program finds what is offered in the last workflow called OFFER, and puts a
    message in the queue of that name. Returns the offers: `name`, `about` and `history`.
    """
    offers = []
    for workflow in workflows:
        name = getattr(workflow, "dbos_function_name", None)
        if name is None:
            raise ConfigError(f"{workflow!r} isn't a DBOS workflow")
        signature = inspect.signature(workflow)
        try:
            signature.bind("text")
        except TypeError as exc:
            raise ConfigError(f"{name} must work with one argument, the message: {exc}") from exc
        about = (inspect.getdoc(workflow) or "").split("\n")[0]
        offers.append({"name": name, "about": about, "history": "history" in signature.parameters})
    DBOS.register_queue(OFFER, on_conflict="always_update")
    last = DBOS.list_workflows(name=OFFER, status="SUCCESS", sort_desc=True, limit=1)
    if not last or last[0].output != offers:
        # Registered here and not on import. That would change the version that DBOS works out
        # for every program, and runs of the old version aren't continued.
        record = DBOS.workflow(name=OFFER)(_offer)
        DBOS.start_workflow(record, offers).get_result()
    return offers


def serve(*workflows: Callable[..., Any]) -> None:
    """offer() these workflows, and keep the program running until Ctrl-C."""
    offer(*workflows)
    names = ", ".join(workflow.dbos_function_name for workflow in workflows)  # type: ignore[attr-defined]
    print(
        f"Ready to run {names} for other programs. Press Ctrl-C to stop.",
        flush=True,
    )
    try:
        # Not one endless wait: a Ctrl-C that arrives in another thread wouldn't end it.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping.", flush=True)


def _offer(offers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return offers


def _check_in_workflow(what: str) -> None:
    if DBOS.workflow_id is None or DBOS.step_status is not None:
        raise ConfigError(f"{what} must be called from a DBOS workflow, and not from a step")


def _question(id: str, asker: str, call: ToolCall) -> dict[str, Any]:
    data = {**call.model_dump(mode="json"), "agent": call.agent, "interrupted": call.interrupted}
    return {"id": id, "asker": asker, "call": data}


def _ask(questions: list[dict[str, Any]]) -> dict[str, Decision]:
    """Wait until every question is answered. The answers are by the id of the call."""
    decisions: dict[str, Decision] = {}
    for index, question in enumerate(questions):
        DBOS.set_event(_EVENT, questions[index:])
        while (data := DBOS.recv(question["id"], timeout_seconds=_A_YEAR)) is None:
            pass
        decisions[question["call"]["id"]] = _to_decision(data)
    DBOS.set_event(_EVENT, [])
    return decisions


# Answers are stored as plain data, so that they can be read whichever serializer DBOS uses.
def _to_data(decision: Decision) -> dict[str, Any]:
    match decision:
        case Edit(arguments):
            return {"type": "edit", "arguments": arguments}
        case Reject(reason):
            return {"type": "reject", "reason": reason}
        case Respond(text):
            return {"type": "respond", "text": text}
    if decision is RUN_AGAIN:
        return {"type": "run_again"}
    return {"type": "approve" if decision is True else "decline"}


def _to_decision(data: dict[str, Any]) -> Decision:
    match data:
        case {"type": "edit", "arguments": arguments}:
            return Edit(arguments)
        case {"type": "reject", "reason": reason}:
            return Reject(reason)
        case {"type": "respond", "text": text}:
            return Respond(text)
        case {"type": "run_again"}:
            return RUN_AGAIN
    return data == {"type": "approve"}


def _parse(text: str, schema: dict[str, Any] | type[BaseModel] | None) -> Any:
    if schema is None:
        return None
    return schema.model_validate_json(text) if isinstance(schema, type) else json.loads(text)
