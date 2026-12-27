"""An assistant that remembers between runs, in memories.db in this folder.

    python examples/memory.py "I'm Sam, and I prefer metric units" anthropic claude-opus-5-6
    python examples/memory.py "How tall is Everest?" anthropic claude-opus-5-6

Without a provider and model, a mock repeats what you say.
"""

import sys

from agentcrux import (
    LLMLayerConfig,
    get_llm_provider,
    get_memory_provider,
    memory_tools,
    run_tools,
)

question = sys.argv[1] if len(sys.argv) > 1 else "Hello"
provider, model = sys.argv[2:4] if len(sys.argv) > 3 else ("mock", None)
llm = get_llm_provider(LLMLayerConfig(provider=provider, model=model))
memory = get_memory_provider()


def approve(call) -> bool:
    try:
        return input(f"Remember {call.arguments['text']!r}? [y/N] ") == "y"
    except EOFError:
        return False


print(run_tools(llm, question, memory_tools(memory), approve=approve).text)
