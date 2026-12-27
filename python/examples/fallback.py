"""Use a local Ollama model, and Claude whenever Ollama isn't running.

Needs `pip install "agentcrux[openai,anthropic]"` and Anthropic credentials.
"""

from agentcrux import LLMLayerConfig, get_llm_provider

llm = get_llm_provider(
    LLMLayerConfig(
        provider="fallback",
        providers=[
            LLMLayerConfig(
                provider="openai", model="llama3.2", base_url="http://localhost:11434/v1"
            ),
            LLMLayerConfig(provider="anthropic", model="claude-opus-5-6"),
        ],
    )
)
response = llm.complete("Say hello.")
print(f"{response.provider}/{response.model}: {response.text}")
