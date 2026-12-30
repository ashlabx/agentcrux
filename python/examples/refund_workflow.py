"""A workflow with an agent in it, which survives a crash without refunding twice.

    pip install "agentcrux[dbos]"
    python examples/refund_workflow.py crash    # stops halfway through the refund
    python examples/refund_workflow.py          # goes on, and asks what happened

It's scripted, so it works offline. It keeps its files, workflows.db and conversations.db, in
this folder. Delete both to start over.
"""

import os
import sys
import time

from dbos import DBOS, SetWorkflowID

from agentcrux import RUN_AGAIN, Respond, ToolCall, get_conversation_provider, tool
from agentcrux.llm import MockLLMProvider
from agentcrux.workflows import agent_step, answer, open_questions, run_once

DBOS(
    config={
        "name": "refunds",
        "system_database_url": "sqlite:///workflows.db",
        "log_level": "ERROR",
        "run_admin_server": False,
    }
)
chats = get_conversation_provider()


@tool(repeatable=True)  # looking twice does no harm
def find_payment(order: int) -> str:
    """Look up a payment."""
    return "19.90, paid by card"


@tool
def refund(order: int, amount: float) -> str:
    """Refund an order."""
    print(f"Refunding {amount} for order {order}", flush=True)
    if "crash" in sys.argv:
        os._exit(1)  # the refund is paid, but the program never gets to say so
    return "Refunded"


class Script(MockLLMProvider):
    """Stands for a real model."""

    def call(self, request):
        replies = [
            ToolCall(id="1", name="find_payment", arguments={"order": 42}),
            ToolCall(id="2", name="refund", arguments={"order": 42, "amount": 19.90}),
            "I refunded 19.90 for order 42.",
        ]
        done = sum(message.role == "assistant" for message in request.messages)
        return MockLLMProvider(replies=replies[done:]).call(request)


@DBOS.step()
def in_stock(order: int) -> bool:
    print("Checking the stock")
    return False


@run_once
def tell_customer(text: str) -> None:
    print("Email:", text)


@DBOS.workflow()
def handle_return(order: int) -> str:
    if in_stock(order):
        return "Sent a new one"
    run = agent_step(Script(), f"Refund order {order}", [find_payment, refund], chats=chats)
    tell_customer(run.text)
    return run.text


if __name__ == "__main__":
    DBOS.launch()
    with SetWorkflowID("return-42"):  # starting it again goes on with the same one
        workflow = DBOS.start_workflow(handle_return, 42)
    answered = set()
    while workflow.get_status().status in ("ENQUEUED", "PENDING"):
        for question in open_questions():
            if question.id in answered:  # the workflow needs a moment to notice
                continue
            print(f"{question.call.name} with {question.call.arguments} may have run already.")
            text = input("What happened? (or type: again) ")
            answer(question, RUN_AGAIN if text == "again" else Respond(text))
            answered.add(question.id)
        time.sleep(0.1)
    print("Done:", workflow.get_result())
    DBOS.destroy()
