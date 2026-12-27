"""Stream a reply from any provider, and see what the call used.

python examples/chat.py                                   # mock, works offline
python examples/chat.py anthropic claude-opus-5-6
python examples/chat.py openai llama3.2 http://localhost:11434/v1    # Ollama
"""

import sys

from agentcrux import (
    LLMLayerConfig,
    ObservabilityLayerConfig,
    get_llm_provider,
    get_observability_provider,
)

provider, model, base_url = (sys.argv[1:] + ["mock", None, None][len(sys.argv) - 1 :])[:3]

llm = get_llm_provider(
    LLMLayerConfig(provider=provider, model=model, base_url=base_url),
    observability=get_observability_provider(ObservabilityLayerConfig(provider="stdlib")),
)
for event in llm.stream("Name three uses for a paperclip."):
    print(event.text, end="", flush=True)
print()
