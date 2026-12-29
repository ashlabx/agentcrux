# Seeing what an agent does

Nothing is recorded until you ask for it. This agent logs each step, and keeps totals:

```python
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
```

It prints the answer and the totals, and logs each step as a line of JSON. Shortened:

```text
{"event": "agent.run.start", "tool_count": 1, ...}
{"event": "llm.call.end", "stop_reason": "tool_use", "output_tokens": 1, "duration_ms": 0.2, ...}
{"event": "tool.call.end", "tool": "get_weather", "status": "ok", "duration_ms": 0.3, ...}
{"event": "llm.call.end", "stop_reason": "stop", "output_tokens": 5, "duration_ms": 0.1, ...}
{"event": "agent.run.end", "rounds": 2, "stop_reason": "stop", "duration_ms": 1.6, ...}
```

- **Real models:** pass the same `**telemetry` to `get_llm_provider()`, and to `run_tools()`.
- **Private by default:** what's sent to and from the model is left out unless you set
  `record_content=True`.
- **Cost:** needs `pricing` in the LLM's config. `run.cost` then has it for one run.
- **OpenTelemetry:** use `provider="otel"` for both, and `pip install "agentcrux[otel]"`.
- **Workflows:** the spans of an agent in a [workflow](workflows.md) also carry the id of the
  workflow and the name of the step, if you pass `observability` to `agent_step()`.
- **Your own steps:** see [`telemetry.py`](../examples/telemetry.py).

Example: [`watch_agent.py`](../examples/watch_agent.py), which is the program above.

[All pages](README.md)
