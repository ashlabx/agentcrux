"""Use tools from an MCP server, and show what happens as it happens.

    python examples/mcp_tools.py                             # scripted, works offline
    python examples/mcp_tools.py anthropic claude-opus-5-6

Needs the `mcp` extra. The server is at the bottom of this file.
"""

import sys

from agentcrux import LLMLayerConfig, ToolCall, get_llm_provider, stream_tools
from agentcrux.llm import MockLLMProvider


def main() -> None:
    from agentcrux.tools.mcp_provider import McpToolProvider

    if len(sys.argv) > 2:
        llm = get_llm_provider(LLMLayerConfig(provider=sys.argv[1], model=sys.argv[2]))
    else:
        lookup = ToolCall(id="1", name="shop_price", arguments={"item": "tea"})
        llm = MockLLMProvider(replies=[lookup, "Tea costs 3 euros."])

    command = [sys.executable, __file__, "serve"]
    with McpToolProvider(command=command, prefix="shop_", trusted=["price"]) as shop:
        for event in stream_tools(llm, "How much is tea?", shop):
            if event.type == "text":
                print(event.text, end="", flush=True)
            elif event.type == "tool_start":
                print(f"[{event.call.name} {event.call.arguments}]")
            elif event.type == "tool_end":
                print(f"[-> {event.result.output}]")
    print()


def serve() -> None:
    from mcp.server import MCPServer

    server = MCPServer("shop")

    @server.tool()
    def price(item: str) -> str:
        """Look up what an item costs."""
        return {"tea": "3 euros", "coffee": "4 euros"}.get(item.lower(), "not sold here")

    server.run()


if __name__ == "__main__":
    serve() if sys.argv[1:] == ["serve"] else main()
