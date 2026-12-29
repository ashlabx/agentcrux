"""Six agents handle a complaint in one workflow, and a person approves the refund.

    pip install "agentcrux[dbos]"
    python examples/team_workflow.py                              # scripted, works offline
    python examples/team_workflow.py anthropic claude-opus-5-6

Three agents look into it at the same time. One decides, one writes the reply, and one reviews
it, until it's good enough to send. The refund waits until you approve or decline it.

It keeps its files, workflows.db and conversations.db, in this folder. Delete both to start over.
"""

import sys
import time

from dbos import DBOS, SetWorkflowID
from pydantic import BaseModel

from agentcrux import (
    LLMLayerConfig,
    Respond,
    ToolCall,
    get_conversation_provider,
    get_llm_provider,
    tool,
)
from agentcrux.dbos import agent_step, answer, open_questions, run_once
from agentcrux.llm import MockLLMProvider

DBOS(
    config={
        "name": "complaints",
        "system_database_url": "sqlite:///workflows.db",
        "log_level": "ERROR",
        "run_admin_server": False,
    }
)
chats = get_conversation_provider()
COMPLAINT = "Order 42: the lamp arrived broken, and I need one by Friday. Can I get my money back?"


class Script(MockLLMProvider):
    """Stands for a real model. It finds its place again after a crash."""

    def __init__(self, *script):
        super().__init__()
        self.script = script

    def call(self, request):
        done = sum(message.role == "assistant" for message in request.messages)
        return MockLLMProvider(replies=self.script[done:]).call(request)


def ask(name, system, task, tools=(), script=(), **options):
    """Let one agent do its part. It uses a real model if one was named."""
    if len(sys.argv) > 2:
        llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
    else:
        llm = Script(*script)
    return agent_step(llm, task, list(tools), system=system, chats=chats, name=name, **options)


# --- what the agents can do


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return "1 lamp, 39.90, paid by card, delivered yesterday"


@tool(repeatable=True)
def read_policy(topic: str) -> str:
    """Read the shop's rules about a topic."""
    return "Items that arrive broken are refunded in full within 30 days, without a return."


@tool(repeatable=True)
def find_claims(order: int) -> str:
    """Look up earlier claims by the customer who placed an order."""
    return "No earlier claims. Customer since 2021."


@tool(needs_approval=True)
def refund(order: int, amount: float) -> str:
    """Pay money back to a customer."""
    print(f"Refunding {amount} for order {order}", flush=True)
    return f"Refunded {amount}. It arrives within 3 days."


@run_once
def send_email(text: str) -> None:
    print(f"\nEmail:\n{text}\n", flush=True)


# --- the workflow


@DBOS.workflow()
def check_order(complaint: str) -> str:
    call = ToolCall(id="1", name="find_order", arguments={"order": 42})
    script = [call, "One lamp for 39.90, paid by card and delivered yesterday."]
    system = "Look up the order. State the facts in one sentence."
    return ask("order_agent", system, complaint, [find_order], script).text


@DBOS.workflow()
def check_policy(complaint: str) -> str:
    call = ToolCall(id="1", name="read_policy", arguments={"topic": "broken items"})
    script = [call, "Broken items are refunded in full within 30 days, without a return."]
    system = "Find the shop's rule for this. State it in one sentence, and don't decide the case."
    return ask("policy_agent", system, complaint, [read_policy], script).text


@DBOS.workflow()
def check_customer(complaint: str) -> str:
    call = ToolCall(id="1", name="find_claims", arguments={"order": 42})
    script = [call, "A customer since 2021, with no earlier claims."]
    system = "Look up the customer's earlier claims. State the facts in one sentence."
    return ask("customer_agent", system, complaint, [find_claims], script).text


class Review(BaseModel):
    good: bool
    comment: str


@DBOS.workflow()
def handle_complaint(complaint: str) -> str:
    checks = (check_order, check_policy, check_customer)
    running = [DBOS.start_workflow(check, complaint) for check in checks]  # at the same time
    findings = "\n".join(f"- {check.get_result()}" for check in running)

    call = ToolCall(id="1", name="refund", arguments={"order": 42, "amount": 39.90})
    decision = ask(
        "decision_agent",
        "Decide about the complaint, and refund the customer if the shop's rules allow it. "
        "Then say in one or two sentences what was done.",
        f"Complaint: {complaint}\n\nFindings:\n{findings}",
        [refund],
        [call, "The case is settled as the refund tool reported."],
    ).text

    comment = ""
    for _ in range(3):
        draft = ask(
            "writer",
            "Write a short, friendly reply to the customer. Promise nothing that wasn't done. "
            "Reply with the email's text only.",
            f"Complaint: {complaint}\n\nWhat was done: {decision}\n\nTo improve: {comment or '-'}",
            script=[
                "Dear customer, we're sorry that your lamp arrived broken. Your request has been "
                + ("handled. We can't promise a new one by Friday." if comment else "handled.")
            ],
        ).text
        review = ask(
            "reviewer",
            "Check a reply to a customer. It's good if it is friendly, answers everything the "
            "customer asked, and matches what was done. If not, say what to improve.",
            f"Complaint: {complaint}\n\nWhat was done: {decision}\n\nReply: {draft}",
            script=[
                {"good": True, "comment": "Clear and honest."}
                if comment
                else {"good": False, "comment": "It doesn't say anything about Friday."}
            ],
            output_schema=Review,
        ).output
        if review.good:
            send_email(draft)
            return draft
        comment = review.comment
    raise RuntimeError("none of the replies passed the review")


if __name__ == "__main__":
    DBOS.launch()
    with SetWorkflowID("complaint-42"):  # starting it again goes on with the same one
        workflow = DBOS.start_workflow(handle_complaint, COMPLAINT)
    answered = set()
    while workflow.get_status().status in ("ENQUEUED", "PENDING"):
        for question in open_questions():
            if question.id in answered:  # the workflow needs a moment to notice
                continue
            call = question.call
            print(f"{question.asker} wants to call {call.name} with {call.arguments}")
            if call.interrupted:  # the program stopped during the call
                answer(question, Respond(input("It may have run already. What happened? ")))
            else:
                answer(question, input("Approve? (y/n) ") == "y")
            answered.add(question.id)
        time.sleep(0.1)
    workflow.get_result()  # raises the error if it failed
    print("Done")
    DBOS.destroy()
