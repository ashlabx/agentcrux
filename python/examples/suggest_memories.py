"""Suggests what to remember from a chat, and saves what you agree to.

    python examples/suggest_memories.py
    python examples/suggest_memories.py anthropic claude-opus-5-6

Without a provider and model, a mock gives a scripted answer. Memories are kept
in memories.db in this folder.
"""

import sys

from agentcrux import (
    LLMLayerConfig,
    Message,
    get_llm_provider,
    get_memory_provider,
    suggest_memories,
)
from agentcrux.llm import MockLLMProvider

CHAT = [
    Message.user("I'm Sam. I moved to Oslo last month, so which coat do I need for January?"),
    Message(role="assistant", content="A down coat with a hood, for about -5 degrees."),
    Message.user("Thanks! Something without wool then, I'm allergic to it."),
]
SCRIPT = (
    '{"facts": [{"text": "Sam lives in Oslo", "quote": "I moved to Oslo", "replaces": 0},'
    ' {"text": "Sam is allergic to wool", "quote": "I\'m allergic to it", "replaces": 0}]}'
)

if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
else:
    llm = MockLLMProvider(replies=[SCRIPT])
memory = get_memory_provider()


def agreed(question: str) -> bool:
    try:
        return input(f"{question} [y/N] ") == "y"
    except EOFError:
        return False


for found in suggest_memories(llm, CHAT, memory):
    print(f'\nYou said: "{found.quote}"')
    if agreed(f"Remember {found.text!r}?"):
        memory.add(found.text)
        print("Saved:", found.text)
        if found.replaces and agreed(f"Forget {found.replaces.text!r}?"):
            memory.delete(found.replaces.id)
