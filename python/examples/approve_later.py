"""Pause until someone approves a risky call, even if that is tomorrow.

    python examples/approve_later.py                    # asks for the email, and pauses
    python examples/approve_later.py yes                # approves it
    python examples/approve_later.py ana@example.com    # or sends it to someone else
    python examples/approve_later.py no                 # or refuses

It's scripted, so it works offline. The chat is saved in conversations.db in this folder.
"""

import sys

from agentcrux import (
    LATER,
    Edit,
    Reject,
    ToolCall,
    get_conversation_provider,
    run_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider


@tool(needs_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"Sent to {to}"  # a real tool would send it


chats = get_conversation_provider()
chat = chats.load("refund-42")
answer = sys.argv[1] if len(sys.argv) > 1 else None

if answer is None:
    email = {"to": "sam@example.com", "body": "Your refund is on its way."}
    llm = MockLLMProvider(replies=[ToolCall(id="1", name="send_email", arguments=email)])
    run = run_tools(llm, "Tell Sam about it.", [send_email], approve=lambda call: LATER)
    chats.save(chat, run.messages)
    for call in chat.pending:
        print(f"Waiting for approval: {call.name} with {call.arguments}")
elif not chat.pending:
    print("Nothing is waiting.")
else:
    if answer == "yes":
        decision = True
    elif answer == "no":
        decision = Reject("Not today.")
    else:
        decision = Edit({"to": answer})
    chats.claim(chat)  # nobody else can approve it now
    run = run_tools(
        MockLLMProvider(replies=["That's done."]),
        chat.messages,
        [send_email],
        approve=lambda call: LATER,  # for calls the model makes from here on
        decisions={call.id: decision for call in chat.pending},
    )
    chats.save(chat, run.messages)
    for message in run.messages:
        print(f"{message.role}: {message.content or [call.name for call in message.tool_calls]}")
