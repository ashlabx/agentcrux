"""Steps of a workflow that aren't repeated after a crash."""

import contextlib
import functools
import inspect
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ParamSpec, Protocol, TypeVar, cast, overload

from dbos import DBOS
from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from .._telemetry import workflow_step
from ..conversations import ConversationProvider
from ..errors import (
    AgentCruxError,
    ConfigError,
    ConversationConflictError,
    CostLimitError,
    LLMUnavailableError,
    ToolBlocked,
)
from ..llm import LLMProvider, Message, ToolCall, Usage
from ..tools import (
    LATER,
    RUN_AGAIN,
    Decision,
    Edit,
    Reject,
    Respond,
    ToolProvider,
    run_tools,
    stream_tools,
)
from ..tools.function_tool import FunctionTool
from ..tools.runner import ToolRun, Tools
from .questions import make_limit_question, make_question, wait_for_answers
from .record import done_by_agent, entry
from .streaming import Writer

P = ParamSpec("P")
R = TypeVar("R")

MARK = "agentcrux"
"""In what the first half of each step leaves in DBOS, so that other programs can tell it apart."""


@dataclass(frozen=True)
class AgentResult:
    """What agent_step() returns."""

    text: str
    output: Any
    """The parsed reply, when output_schema was given."""
    usage: Usage
    """Tokens used. Replies from before a crash, and those of other agents, aren't counted."""
    cost: float | None
    """Cost of the same replies, when the LLM config has `pricing`."""
    conversation_id: str
    """Where the agent's messages are, in `chats`."""


class Spending(Protocol):
    """Limits that a person can raise."""

    def go_on(self) -> None:
        """Allow this task as much again. It can be called twice after a crash."""

    def stop(self) -> None:
        """Don't ask about this task again."""


class WorkflowTool(FunctionTool):
    """Lets the agent of an agent_step() give a task to a workflow, such as another agent.

    The workflow runs next to the step, not in it. So it can wait for a person, and
    after a crash it goes on where it was.
    """

    def __init__(self, workflow: Callable[[str], Any], *, name: str, description: str) -> None:
        def ask(task: str) -> str:
            """
            Args:
                task: What to do, with everything needed to do it. The agent sees only this,
                    not the conversation so far, and doesn't remember earlier tasks.
            """
            raise ConfigError(f"{name} only works in an agent_step()")

        # Asking for approval makes the agent stop here, and agent_step() then does the rest.
        super().__init__(ask, name=name, description=description, needs_approval=True)
        self.workflow = workflow


def agent_step(
    llm: LLMProvider,
    messages: str | Sequence[Message],
    tools: Tools,
    *,
    chats: ConversationProvider,
    name: str = "agent",
    stream: bool = False,
    spending: Spending | None = None,
    **options: Any,
) -> AgentResult:
    """run_tools() for use in a DBOS workflow. Call it from the workflow, not from a step.

    After a crash the agent goes on where it was. If a tool may have run already, and
    isn't repeatable, the workflow waits for an answer(). It also waits when a tool needs
    approval, unless you pass `approve`.

    chats    where to keep the agent's messages. They must outlast a crash, so use one
             that saves to disk
    name     what to call the agent in DBOS and in questions
    stream   whether run_events() can show what it does while it works. Text comes only
             without an output_schema. It is shown before an `after` hook of the LLM sees it
    spending the limits of an app. When one is reached, the workflow asks whether to go on

    The remaining arguments are the same as for run_tools(), except `save` and `decisions`.
    """
    if taken := {"save", "decisions"} & options.keys():
        raise ConfigError(f"agent_step() does this itself: {', '.join(sorted(taken))}")
    _check_in_workflow("agent_step()")
    schema = options.get("output_schema")
    approve = options.get("approve") or (lambda call: LATER)
    given = [] if isinstance(tools, ToolProvider) else tools
    helpers = {tool.name: tool for tool in given if isinstance(tool, WorkflowTool)}
    options["approve"] = lambda call: LATER if call.name in helpers else approve(call)

    before = 1 if isinstance(messages, str) else len(messages)

    def done() -> list[dict[str, Any]]:
        others = [tool for tool in given if not isinstance(tool, WorkflowTool)]
        found = done_by_agent(
            chats.load(id).messages[before:], tools if isinstance(tools, ToolProvider) else others
        )
        # What a helper did is on record in its own workflow.
        return [one for one in found if one["tool"] not in helpers]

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
            return {"text": chat.messages[-1].content, "done": done()}
        token = workflow_step.set((str(DBOS.workflow_id), name))
        writer = Writer(name, id, chat.messages[before:]) if stream else None

        def save(messages: list[Message]) -> None:
            if writer:
                writer.before_save()
            chats.save(chat, messages)
            if writer:
                writer.after_save(messages[before:])

        more = {**options, "save": save, "decisions": decisions}
        try:
            if writer:
                for event in stream_tools(llm, chat.messages, tools, **more):
                    if event.type != "text" or schema is None:
                        writer.event(event)
                run = cast(ToolRun, event.run)
                for call in run.pending:
                    if call.name in helpers:
                        writer.call("tool_start", call)
            else:
                run = run_tools(llm, chat.messages, tools, **more)
        except CostLimitError as exc:
            if spending is None or exc.per is None:
                raise
            # The model wasn't called, and everything before that is saved.
            question = make_limit_question(f"{DBOS.step_id}/limit", name, exc)
            return {"done": done(), "limit": question, "error": str(exc)}
        finally:
            workflow_step.reset(token)
        return {
            "text": run.text,
            "done": done(),
            "usage": run.usage.model_dump(),
            "cost": run.cost,
            "questions": [
                make_question(f"{DBOS.step_id}/{call.id}", name, call)
                for call in run.pending
                if call.name not in helpers
            ],
            "tasks": [
                {"id": call.id, "helper": call.name, "task": call.arguments["task"]}
                for call in run.pending
                if call.name in helpers
            ],
        }

    id = DBOS.run_step({"name": f"{name}.start"}, start)["conversation"]
    decisions: dict[str, Decision] = {}
    replies: dict[str, Respond] = {}
    usage: dict[str, int] = {}
    costs = []
    while True:
        try:
            now = DBOS.run_step(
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
        except Exception:
            with contextlib.suppress(Exception):
                DBOS.run_step({"name": f"{name}.failed"}, lambda: {"done": done()})
            raise
        for kind, count in now.get("usage", {}).items():
            usage[kind] = usage.get(kind, 0) + count
        if now.get("cost") is not None:
            costs.append(now["cost"])
        if question := now.get("limit"):
            (decision,) = wait_for_answers([question]).values()
            assert spending is not None
            act = spending.go_on if decision is True else spending.stop
            DBOS.run_step({"name": f"{name}.limit"}, act)
            if decision is not True:
                raise CostLimitError(now["error"])
            decisions = {}
            continue
        questions, tasks = now.get("questions"), now.get("tasks", [])
        if not questions and not tasks:
            break
        running = {
            task["id"]: _start(helpers.get(task["helper"]), task)
            for task in tasks
            if task["id"] not in replies
        }
        decisions = wait_for_answers(questions) if questions else {}
        for call_id, workflow in running.items():
            replies[call_id] = _reply(workflow)
        decisions |= {task["id"]: replies[task["id"]] for task in tasks}
    return AgentResult(
        text=now["text"],
        output=_parse(now["text"], schema),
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

    def show(args: Any, kwargs: Any) -> dict[str, Any]:
        arguments = inspect.signature(function).bind(*args, **kwargs).arguments
        return dict(to_jsonable_python(dict(arguments), fallback=str))

    def ask(args: Any, kwargs: Any, interrupted: bool) -> dict[str, Any]:
        call = ToolCall(id="", name=name, arguments=show(args, kwargs), interrupted=interrupted)
        return {"question": make_question(str(DBOS.step_id), name, call)}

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
            (decision,) = wait_for_answers([asked["question"]]).values()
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
                    shown = show(args, kwargs)  # noqa: B023
                    result = function(*args, **kwargs)  # noqa: B023
                    return {"result": result, "did": entry(name, shown, result)}
                return ask(args, kwargs, True)  # noqa: B023

            DBOS.run_step({"name": f"{name}.start"}, start)
            done = DBOS.run_step({"name": name}, step)
            if "question" not in done:
                return done["result"]
            (decision,) = wait_for_answers([done["question"]]).values()
            if isinstance(decision, Respond):
                return decision.text
            if decision is not RUN_AGAIN:
                raise blocked(decision)

    return cast(Callable[P, R], wrapper)


def _start(helper: WorkflowTool | None, task: dict[str, str]) -> Any:
    if helper is None:
        raise ConfigError(f"{task['helper']!r} has a task, but isn't among the tools anymore")
    return DBOS.start_workflow(helper.workflow, task["task"])


def _reply(workflow: Any) -> Respond:
    try:
        result = workflow.get_result()
    except ConfigError:
        raise
    except AgentCruxError as exc:
        return Respond(f"It failed: {type(exc).__name__}: {exc}")
    return Respond(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))


def _check_in_workflow(what: str) -> None:
    if DBOS.workflow_id is None or DBOS.step_status is not None:
        raise ConfigError(f"{what} must be called from a DBOS workflow, and not from a step")


def _parse(text: str, schema: dict[str, Any] | type[BaseModel] | None) -> Any:
    if schema is None:
        return None
    return schema.model_validate_json(text) if isinstance(schema, type) else json.loads(text)
