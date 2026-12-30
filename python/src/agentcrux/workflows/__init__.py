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

from ..errors import MissingDependencyError

try:
    from dbos import DBOS, DBOSClient
except ImportError as exc:
    raise MissingDependencyError(
        "agentcrux.workflows needs the 'dbos' extra: pip install \"agentcrux[dbos]\""
    ) from exc

from .questions import Question, answer, open_questions
from .record import chat_messages
from .serving import OFFER, offer, serve
from .steps import MARK, AgentResult, agent_step, run_once
from .streaming import RunEvent, arun_events, run_events

__all__ = [
    "DBOS",
    "DBOSClient",
    "MARK",
    "OFFER",
    "AgentResult",
    "Question",
    "RunEvent",
    "agent_step",
    "answer",
    "arun_events",
    "chat_messages",
    "offer",
    "open_questions",
    "run_events",
    "run_once",
    "serve",
]
