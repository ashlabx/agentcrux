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
run = run_tools(
    llm,
    messages,
    tools,
    approve=lambda call: LATER,
    save=lambda messages: chats.save(chat, messages),
)
for call in run.pending:
    print(call.id, call.name, call.arguments)  # show these to someone

# Tomorrow: go on with their answers, by the id of each call
chat = chats.load("refund-42")
run = run_tools(
    llm,
    chat.messages,
    tools,
    approve=lambda call: LATER,
    decisions={"call_1": True},
    save=lambda messages: chats.save(chat, messages),
)
```

- **Check `run.pending`:** if it isn't empty, the run has paused and there is no answer yet.
  `chat.pending` lists the same calls of a saved chat.
- **Nothing is half done:** the model can ask for several tools at once. If one has to wait, none
  of them runs until you go on. `before` then sees them all again.
- **`decisions`** takes the same answers as `approve`. Give them all together: if a call still has
  to wait, the others are asked about again.
- **Two people at once:** with `save`, only one of them can go on. The other gets a
  `ConversationConflictError` before any tool runs, or finds that the call has already begun.
- **Same arguments only:** if your `before` hook now gives a call other arguments than were
  approved, `approve` is asked again.
- **Who may approve** is up to your app. agentcrux doesn't know who is answering.
- **Agents that help each other:** one made with `agent_tool()` can't pause halfway. Ask before
  giving it a task, with `needs_approval=True`.
- **Limits and cost** count from zero when you go on.

Example: [`approve_later.py`](../examples/approve_later.py).

## Surviving a crash

With `save`, a run that stopped halfway can go on where it was, whether the program was killed or
the model failed to answer:

```python
from agentcrux import Message, get_conversation_provider, run_tools, tool


@tool(repeatable=True)  # running it twice does no harm
def find_order(number: int) -> str:
    """Look up an order."""
    ...


@tool
def refund(number: int, amount: float) -> str:
    """Refund an order."""
    ...


chats = get_conversation_provider()
chat = chats.load("order-42")
messages = chat.messages if chat.unfinished else [Message.user("Refund order 42")]
run = run_tools(
    llm, messages, [find_order, refund], save=lambda messages: chats.save(chat, messages)
)
```

The chat is saved after each reply, before tools start and as each one finishes. On the next run,
each tool call that the model had asked for is treated like this:

| It had | What happens |
| --- | --- |
| Finished | Its result is used |
| Not started | It runs, after approval if it needs that |
| Started, and is `repeatable` | It runs again |
| Started, and isn't `repeatable` | The run pauses, as it may have run already |

In the last case the call is in `run.pending`, with `call.interrupted` set. Find out what happened,
and go on with one of these in `decisions`:

- `Respond("The refund went through")` if it did.
- `RUN_AGAIN` if it didn't. `True` isn't enough, as that may be an old approval.
- `Reject("Leave it")` to do nothing more.

**Good to know**

- **Mark tools that only look something up** as `repeatable`, or you will be asked about those too.
  The tools for searching your documents and memories already are.
- **Payments and the like:** `current_call().id`, from `agentcrux`, stays the same when a call is made
  again. Many services accept such an id and ignore a request they have seen before.
- **No tool can be sure to run exactly once.** If a program stops right after it did something,
  only a person or the other service can tell. agentcrux notices that, and asks.
- **`interrupted` can also mean "still running"** in another program. Make sure that it has stopped.
- **Your own storage:** `save` can be any function that takes the messages. It should refuse to
  overwrite newer ones, as `chats.save()` does, or two programs could run the same tool.
- **An agent used as a tool** counts as one call. Use `agent_tool(..., repeatable=True)` only if none of
  its tools does harm when run twice.
- **`after` hooks** run as soon as each tool ends, so not always in the order of the calls.

If the agent is one step among others, see [workflows](workflows.md).

Example: [`survive_a_crash.py`](../examples/survive_a_crash.py).

## Locking a tool in

The model chooses the arguments of a tool, so a tool that opens files may be asked to open the wrong
ones. `@locked` gives it only the folders that you name:

```python
from agentcrux import locked, tool


@tool(repeatable=True)
@locked(reads=["~/invoices"])
def read_invoice(path: str) -> str:
    """Read an invoice.

    Args:
        path: The whole path of the file.
    """
    with open(path) as file:
        return file.read()
```

If the model asks for `~/.ssh/id_rsa`, the tool fails, and the model is told why.

| | A locked tool |
| --- | --- |
| Files | reads those in `reads`, and also changes those in `writes` |
| Internet and other programs | none |
| Your environment variables | none, so no keys |
| Time | 60 seconds, set with `timeout` |

**How strong is it?**

- **On a Mac,** the system enforces it, unless your program already runs in a sandbox itself.
- **On Linux and Windows,** only Python does. That stops mistakes and wrong arguments, but not code
  that is written to break out.
- **For code that you don't trust,** such as what a model wrote, use
  [code execution](code-execution.md) in Docker.
- **Everywhere,** it can still find out whether a file exists, and how big it is.

**What to know when you write one**

- **It runs on its own,** in a new Python program for each call, which takes about a tenth of a second
  or more. Import what you need inside the function, only from the standard library. If something is
  missing, you get a `ConfigError` right away.
- **`@locked` comes right above the function,** below `@tool`.
- **Plain values only:** texts, numbers, lists and the like go in. A text comes out, and anything else
  becomes JSON.
- **Not possible:** async functions, SQLite, and deleting a whole folder with `shutil.rmtree`. On
  Windows, also time zones by name, such as `ZoneInfo("Europe/Paris")`.
- **It doesn't replace approval.** Within `writes` it can still overwrite and delete, so use
  `needs_approval=True` if that matters.

Example: [`locked_tool.py`](../examples/locked_tool.py).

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
    repeatable=["read_text_file", "list_directory"],  # after a crash, these simply run again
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
