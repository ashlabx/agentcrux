"""See what an agent does, as logs and totals. Run: python examples/watch_agent.py"""

from agentcrux import (
    MetricsLayerConfig,
    ObservabilityLayerConfig,
    ToolCall,
    get_metrics_provider,
    get_observability_provider,
    run_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider

telemetry = {
    "observability": get_observability_provider(ObservabilityLayerConfig(provider="stdlib")),
    "metrics": get_metrics_provider(MetricsLayerConfig(provider="in_memory")),
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather."""
    return "8 degrees and raining"


# A scripted model, so this runs without an API key.
lookup = ToolCall(id="1", name="get_weather", arguments={"city": "Oslo"})
llm = MockLLMProvider(replies=[lookup, "Yes, it's raining in Oslo."], **telemetry)

run = run_tools(llm, "Do I need an umbrella in Oslo?", [get_weather], **telemetry)
print(run.text)
print(telemetry["metrics"].snapshot()["counters"])
