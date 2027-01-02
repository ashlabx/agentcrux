"""What workflows ask a person, and the answers."""

from dataclasses import dataclass
from typing import Any

from dbos import DBOS, DBOSClient

from ..errors import ConfigError, CostLimitError
from ..llm import ToolCall
from ..tools import LATER, RUN_AGAIN, Decision, Edit, Reject, Respond

_EVENT = "agentcrux.questions"
_A_YEAR = 365 * 24 * 3600.0


@dataclass(frozen=True)
class Question:
    """A workflow is waiting for someone to decide about this call."""

    id: str
    workflow_id: str
    asker: str
    """The name of the agent, or of the run_once() step."""
    call: ToolCall
    """If it was `interrupted`, it may have run already. Otherwise it needs approval."""
    limit: str | None = None
    """Set if a spending limit was reached, for this "task" or for the "day". Then `call` isn't
    a tool, but its arguments say what was `spent`, and what the `limit` is. True goes on for as
    much again."""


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
            limit=item.get("limit"),
        )
        for workflow in running
        for item in source.get_event(workflow.workflow_id, _EVENT, timeout_seconds=0) or []
    ]


def answer(question: Question, decision: Decision, *, client: DBOSClient | None = None) -> None:
    """Tell a workflow what to do about a call. Only the first answer counts.

    True, False, Edit, Reject and Respond are for calls that need approval. For one that
    was interrupted, use Respond to say what happened, RUN_AGAIN to run it, or Reject.
    For a spending limit, use True, False or Reject.
    """
    if decision is LATER:
        raise ConfigError("LATER isn't an answer. Leave the question open instead")
    if question.limit and not (isinstance(decision, bool | Reject)):
        raise ConfigError("for a spending limit, answer with True, False or Reject(...)")
    if question.call.interrupted and (decision is True or isinstance(decision, Edit)):
        raise ConfigError(
            f"{question.call.name} may have run already. Answer with Respond(...) if it did, "
            "or RUN_AGAIN if it didn't"
        )
    (client or DBOS).send(question.workflow_id, _to_data(decision), question.id)


def make_question(id: str, asker: str, call: ToolCall) -> dict[str, Any]:
    data = {**call.model_dump(mode="json"), "agent": call.agent, "interrupted": call.interrupted}
    return {"id": id, "asker": asker, "call": data}


def make_limit_question(id: str, asker: str, error: CostLimitError) -> dict[str, Any]:
    """It looks like a call that needs approval to programs that don't know about limits."""
    arguments = {"spent": error.spent, "limit": error.limit, "per": error.per}
    call = ToolCall(id="limit", name="go_on_spending", arguments=arguments)
    return {**make_question(id, asker, call), "limit": error.per}


def wait_for_answers(questions: list[dict[str, Any]]) -> dict[str, Decision]:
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
