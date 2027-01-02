"""A tool that can only reach one folder, whatever the model asks for.

python examples/locked_tool.py                              # scripted, works offline
python examples/locked_tool.py anthropic claude-opus-5-6
"""

import sys
import tempfile
from pathlib import Path

from agentcrux import LLMLayerConfig, ToolCall, get_llm_provider, locked, run_tools, tool
from agentcrux.llm import MockLLMProvider

home = Path(tempfile.mkdtemp())
(home / "invoices").mkdir()
(home / "invoices" / "may.txt").write_text("May: 120 euros")
(home / "diary.txt").write_text("Nobody should read this.")


@tool(repeatable=True)
@locked(reads=[home / "invoices"])
def read_file(path: str) -> str:
    """Read a file.

    Args:
        path: The whole path.
    """
    with open(path) as file:
        return file.read()


if len(sys.argv) > 2:
    llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
else:
    paths = [str(home / "invoices" / "may.txt"), str(home / "diary.txt")]
    llm = MockLLMProvider(
        replies=[
            [
                ToolCall(id=str(number), name="read_file", arguments={"path": path})
                for number, path in enumerate(paths)
            ],
            "The invoice is over 120 euros. I can't read the diary.",
        ]
    )

run = run_tools(llm, f"Read {home}/invoices/may.txt and {home}/diary.txt.", [read_file])
for message in run.messages:
    print(f"{message.role}: {message.content or [call.arguments for call in message.tool_calls]}")
