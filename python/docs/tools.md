# Giving a model tools

```python
from agentcrux import run_tools, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather.

    Args:
        city: The city's name.
    """
    return "18°C and sunny"


@tool(needs_approval=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    ...


def approve(call) -> bool:
    return input(f"Run {call.name} with {call.arguments}? [y/N] ") == "y"


run = run_tools(llm, "How warm is Oslo?", [get_weather, delete_file], approve=approve)
print(run.text)
```

`run_tools()` calls the model, runs the tools it asks for, and repeats until it answers.
`arun_tools()` is the async version. Type hints become the tool's schema and are checked on
every call.

> **Mark risky tools.** The model chooses when to call a tool and with what, and text it reads
> along the way can influence it. Use `needs_approval=True` for anything that deletes, sends,
> buys or can't be undone. agentcrux can't tell which tools those are.

- **Hooks:** `before(call)` can change the arguments, or raise `ToolBlocked` to stop a call.
  `after(call, result)` can change the result. Any other exception in a hook ends the run.
- **Limits:** 10 rounds, 60 seconds per tool and 50,000 characters per result, set with
  `max_rounds`, `timeout` and `max_result_chars`. Python can't stop a running function, so one
  that times out may still finish.
- **Parallel calls:** tools asked for together run at the same time. Pass `parallel=False` if
  yours aren't thread-safe.
- **Telemetry:** pass `observability` and `metrics` here too. Arguments and results are left
  out unless you set `record_content=True`.

## Showing progress

`stream_tools()` and `astream_tools()` take the same arguments, and yield events as they happen:

```python
for event in stream_tools(llm, "How warm is Oslo?", [get_weather]):
    if event.type == "text":
        print(event.text, end="", flush=True)
    elif event.type == "tool_start":
        print(f"[running {event.call.name}]")
```

The other types are `tool_end`, with a `result`, and `done`, with the same `run` that
`run_tools()` returns. If you stop reading, no further tools are run. In async code, wrap the
stream in `contextlib.aclosing()` if you might stop early.

## Tools from MCP servers

```python
from agentcrux.tools.mcp_provider import McpToolProvider  # pip install "agentcrux[mcp]"

with McpToolProvider(
    command=["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    prefix="files_",
    trusted=["read_text_file", "list_directory"],
) as files:
    run = run_tools(llm, "What's in /tmp?", [files, get_weather], approve=approve)
```

For a server that is already running, use `url=` and `headers=` instead of `command=`.

- **Approval:** every tool needs it unless you name it in `trusted`. The server's own claims
  that a tool is harmless are ignored.
- **Trust the server too:** one started with `command` is a program with your user's access to
  this computer, and approval only covers what the model asks it to do. The names, descriptions
  and results a server sends are also read by the model.
- **Fewer tools:** `only=[...]` offers just those. Each tool's description is sent to the model
  on every round, which costs tokens.
- **Environment:** the program doesn't see your environment variables, apart from a few like
  `PATH`. Pass what it needs with `env={...}`.
- **Text only:** images and other files in results are mentioned to the model, but not shown.

Examples: [`quickstart.py`](../examples/quickstart.py), [`tool_use.py`](../examples/tool_use.py) and
[`mcp_tools.py`](../examples/mcp_tools.py).

[All pages](README.md)
