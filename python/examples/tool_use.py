"""Let a model call Python functions, and ask before the risky one.

python examples/tool_use.py                              # scripted, works offline
python examples/tool_use.py anthropic claude-opus-5-6
"""

import sys

from agentcrux import LLMLayerConfig, ToolCall, get_llm_provider, run_tools, tool
from agentcrux.llm import MockLLMProvider


@tool
def get_weather(city: str) -> str:
    """Get the current weather.

    Args:
        city: The city's name.
    """
    return f"18°C and sunny in {city}"


@tool(needs_approval=True)
def send_email(to: str, body: str) -> str:
    """Send an email."""
    return f"Sent to {to}"  # a real tool would send it


def approve(call: ToolCall) -> bool:
    try:
        return input(f"Run {call.name} with {call.arguments}? [y/N] ").lower() == "y"
    except EOFError:  # nobody is there to answer
        return False


if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
else:
    email = {"to": "sam@example.com", "body": "18°C and sunny in Oslo"}
    llm = MockLLMProvider(
        replies=[
            ToolCall(id="1", name="get_weather", arguments={"city": "Oslo"}),
            ToolCall(id="2", name="send_email", arguments=email),
            "I looked up the weather and tried to email it.",
        ]
    )

run = run_tools(
    llm,
    "Email the weather in Oslo to sam@example.com.",
    tools=[get_weather, send_email],
    approve=approve,
)
for message in run.messages:
    print(f"{message.role}: {message.content or [call.name for call in message.tool_calls]}")
