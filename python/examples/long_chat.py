"""Keeps a long conversation within a size, by dropping or summarizing the oldest part.

    python examples/long_chat.py
    python examples/long_chat.py summarize anthropic claude-opus-5-6

Without a provider and model, a mock repeats what you say.
"""

import sys

from agentcrux import (
    ContextLayerConfig,
    LLMLayerConfig,
    Message,
    get_context_provider,
    get_llm_provider,
)

how = sys.argv[1] if len(sys.argv) > 1 else "drop"
provider, model = sys.argv[2:4] if len(sys.argv) > 3 else ("mock", None)
llm = get_llm_provider(LLMLayerConfig(provider=provider, model=model))

# A tiny limit, to show it at work. A real one might be 100_000.
context = get_context_provider(ContextLayerConfig(provider=how, max_tokens=600), llm=llm)

questions = ["My name is Sam. " + "I like long walks by the sea. " * 20]
questions += [f"Name a town by the sea, number {i}. " + "Any will do. " * 20 for i in range(1, 6)]
questions += ["What is my name?"]

messages = []
for question in questions:
    messages = context.trim([*messages, Message.user(question)]).messages
    if messages[-1].cut:
        print(f"[trimmed: {messages[-1].cut.keep} of {len(messages)} messages are still sent]")
    reply = llm.complete(messages)
    messages.append(reply.to_message())
    print(f"> {question[:40]}\n{reply.text[:200]}\n")
