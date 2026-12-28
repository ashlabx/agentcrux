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

- **Other answers:** `approve` can also change a call, explain a no, or wait. See
  [Approving calls](#approving-calls).
- **Hooks:** `before(call)` can change the arguments, or raise `ToolBlocked` to stop a call.
  `after(call, result)` can change the result. Any other exception in a hook ends the run.
- **Limits:** 10 rounds, 60 seconds per tool and 50,000 characters per result, set with
  `max_rounds`, `timeout` and `max_result_chars`. Python can't stop a running function, so one
  that times out may still finish.
- **Parallel calls:** tools asked for together run at the same time. Pass `parallel=False` if
  yours aren't thread-safe.
- **Telemetry:** pass `observability` and `metrics` here too. Arguments and results are left
  out unless you set `record_content=True`.

## Approving calls

`approve(call)` can return:

| | What happens |
| --- | --- |
| `True` | The tool runs |
| `Edit({"to": "ana@example.com"})` | It runs with those arguments changed, and the model is told which |
| `Reject("Use the test account")` | It doesn't run, and the model is told why |
| `Respond("Already sent")` | It doesn't run, and the model gets this as its result |
| `LATER` | The run pauses, so that someone can answer another time |
| Anything else | It doesn't run, and the model is told that the user declined |

If you have a `before` hook, it checks an edited call again. The call is blocked if the hook would
change it once more, as nobody has approved that version.

### Approving later

With `LATER`, a run can wait for hours, and go on in another program:

```python
from agentcrux import LATER, Message, get_conversation_provider, run_tools

chats = get_conversation_provider()

# Now: ask, and pause if a tool needs approval
chat = chats.load("refund-42")
messages = [*chat.messages, Message.user("Refund order 42")]
run = run_tools(llm, messages, tools, approve=lambda call: LATER)
chats.save(chat, run.messages)
for call in run.pending:
    print(call.id, call.name, call.arguments)  # show these to someone

# Tomorrow: go on with their answers, by the id of each call
chat = chats.load("refund-42")
chats.claim(chat)
run = run_tools(llm, chat.messages, tools, approve=lambda call: LATER, decisions={"call_1": True})
chats.save(chat, run.messages)
```

- **Check `run.pending`:** if it isn't empty, the run has paused and there is no answer yet.
- **Nothing is half done:** the model can ask for several tools at once. If one has to wait, none
  of them runs until you go on. `before` then sees them all again.
- **`decisions`** takes the same answers as `approve`. Give them all together: if a call still has
  to wait, the others are asked about again.
- **`claim()` before you go on,** or a tool could run twice if two people approve it. The second one
  gets a `ConversationConflictError`.
- **After a crash** the chat stays claimed, as a tool may have run. Find out if it did, then use
  `claim(chat, again=True)`. A run can't be continued from halfway through its tools.
- **Same arguments only:** if your `before` hook now gives a call other arguments than were
  approved, `approve` is asked again.
- **Who may approve** is up to your app. agentcrux doesn't know who is answering.
- **Agents that help each other:** one made with `agent_tool()` can't pause halfway. Ask before
  giving it a task, with `needs_approval=True`.
- **Limits and cost** count from zero when you go on.

Example: [`approve_later.py`](../examples/approve_later.py).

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
