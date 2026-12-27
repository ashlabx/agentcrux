"""An MCP server for tests: python mcp_server.py [port]. Without a port, it uses stdio."""

import os
import sys
import time

from mcp.server import MCPServer
from mcp.types import ImageContent, TextContent

server = MCPServer("test")


@server.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


@server.tool()
def broken() -> str:
    """Fail."""
    raise ValueError("oops")


@server.tool()
def crash() -> str:
    """End the server."""
    os._exit(1)


@server.tool()
def slow() -> str:
    """Take a long time."""
    time.sleep(3)
    return "finished"


@server.tool()
def picture() -> list[TextContent | ImageContent]:
    """Draw."""
    return [
        TextContent(type="text", text="A cat"),
        ImageContent(type="image", data="AAAA", mime_type="image/png"),
    ]


@server.tool(name="files/read.text")
def variable(name: str) -> str:
    """Read an environment variable."""
    return os.environ.get(name, "not set")


if len(sys.argv) > 1:
    server.run("streamable-http", port=int(sys.argv[1]))
else:
    server.run()
