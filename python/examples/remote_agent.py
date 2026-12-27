"""Give a task to an agent on another computer, through A2A.

python examples/remote_agent.py https://agents.example.com "What can you do?"
python examples/remote_agent.py https://agents.example.com "..." anthropic claude-opus-5-6

Needs the `a2a` extra. If the agent needs a key, put it in AGENT_TOKEN. Without a
model, the task goes straight to the agent.
"""

import os
import sys

from agentcrux import LLMLayerConfig, ToolCall, get_llm_provider, run_tools
from agentcrux.tools.a2a_provider import A2AToolProvider

if len(sys.argv) not in (3, 5):
    sys.exit(__doc__)
url, task, *model = sys.argv[1:]


def approve(call: ToolCall) -> bool:
    return input(f"Send this to {url}? {call.arguments['task']!r} [y/N] ").lower() == "y"


token = os.environ.get("AGENT_TOKEN")
agent = A2AToolProvider(url, headers={"Authorization": f"Bearer {token}"} if token else None)
if model:
    llm = get_llm_provider(LLMLayerConfig(provider=model[0], model=model[1]))
    print(run_tools(llm, task, [agent], approve=approve).text)
else:
    [tool] = agent.list_tools()
    print(f"{tool.name}: {tool.description}\n")
    print(agent.call_tool(tool.name, {"task": task}).output)
