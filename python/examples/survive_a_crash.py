"""Go on after a crash, without paying a refund twice.

    python examples/survive_a_crash.py crash                # stops halfway through the refund
    python examples/survive_a_crash.py                      # goes on, and asks what happened
    python examples/survive_a_crash.py "it went through"    # tells it, and gets the answer
    python examples/survive_a_crash.py again                # or has it refund once more

It's scripted, so it works offline. The chat is saved in conversations.db in this folder.
"""

import os
import sys

from agentcrux import (
    RUN_AGAIN,
    Message,
    Respond,
    ToolCall,
    get_conversation_provider,
    run_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider

answer = " ".join(sys.argv[1:])


@tool(repeatable=True)  # looking twice does no harm
def find_order(number: int) -> str:
    """Look up an order."""
    return f"Order {number}: 19.90, paid by card"


@tool
def refund(number: int, amount: float) -> str:
    """Refund an order."""
    print(f"Refunding {amount} for order {number}", flush=True)
    if answer == "crash":
        os._exit(1)  # the refund is paid, but the program never gets to say so
    return "Refunded"


SCRIPT = [
    ToolCall(id="1", name="find_order", arguments={"number": 42}),
    ToolCall(id="2", name="refund", arguments={"number": 42, "amount": 19.90}),
    "Order 42 is refunded.",
]

chats = get_conversation_provider()
chat = chats.load("order-42")
messages = chat.messages if chat.unfinished else [*chat.messages, Message.user("Refund order 42")]

decisions = {}
if chat.unfinished and answer:
    decisions = {"2": RUN_AGAIN if answer == "again" else Respond(answer)}

answered = sum(message.role == "assistant" for message in messages) % len(SCRIPT)
run = run_tools(
    MockLLMProvider(replies=SCRIPT[answered:]),
    messages,
    [find_order, refund],
    decisions=decisions,
    save=lambda messages: chats.save(chat, messages),
)
for call in run.pending:
    print(f"{call.name} with {call.arguments} may have run. Check, and say what happened.")
if not run.pending:
    print(run.text)
