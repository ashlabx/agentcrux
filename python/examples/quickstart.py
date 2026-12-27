"""An agent with one tool. Needs Ollama; see the README."""

from agentcrux import LLMLayerConfig, get_llm_provider, run_tools, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather."""
    return "8 degrees and raining"


llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
run = run_tools(llm, "Do I need an umbrella in Oslo?", [get_weather])
print(run.text)
