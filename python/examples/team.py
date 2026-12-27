"""Let one agent give work to two others.

python examples/team.py                              # scripted, works offline
python examples/team.py anthropic claude-opus-5-6
"""

import sys

from agentcrux import (
    LLMLayerConfig,
    MetricsLayerConfig,
    ToolCall,
    agent_tool,
    get_llm_provider,
    get_metrics_provider,
    run_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider

metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))


def model(*script):
    """A real model if one was named, or else one that follows the script."""
    if len(sys.argv) > 2:
        config = LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2])
        return get_llm_provider(config, metrics=metrics)
    return MockLLMProvider(replies=list(script), metrics=metrics)


def call(name: str, **arguments: str) -> ToolCall:
    return ToolCall(id=name, name=name, arguments=arguments)


@tool
def get_weather(city: str) -> str:
    """Get this week's weather in a city."""
    return f"{city}: 8 degrees, with rain until Thursday and sun after that"


@tool(needs_approval=True)
def book_table(restaurant: str, day: str) -> str:
    """Book a table for two at a restaurant."""
    return f"Booked {restaurant} on {day}"  # a real tool would book it


def approve(call: ToolCall) -> bool:
    try:
        question = f"{call.agent} wants to run {call.name} with {call.arguments}. OK? [y/N] "
        return input(question).lower() == "y"
    except EOFError:  # nobody is there to answer
        return False


forecaster = agent_tool(
    "forecaster",
    "Knows the weather. Ask it which day suits a plan.",
    llm=model(call("get_weather", city="Oslo"), "Friday will be sunny."),
    tools=[get_weather],
)
booker = agent_tool(
    "booker",
    "Books restaurants.",
    llm=model(call("book_table", restaurant="Fjord", day="Friday"), "The user said no."),
    tools=[book_table],
)
lead = model(
    call("forecaster", task="Which day this week will be driest in Oslo?"),
    call("booker", task="Book a table for two at Fjord on Friday."),
    "Friday is the best day, but I couldn't book the table.",
)

run = run_tools(
    lead,
    "Book us a table at Fjord in Oslo, on the driest day this week.",
    [forecaster, booker],
    approve=approve,
    metrics=metrics,
)
print(run.text)
for name, count in metrics.snapshot()["counters"].items():
    if name.startswith("tool.calls"):
        print(name, count)
