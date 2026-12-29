# agentcrux console

One page for all your [agentcrux](https://github.com/ashlabx/agentcrux) projects on this computer.
See what your workflows did, and answer the questions they wait for. No account is needed, and
nothing leaves your computer.

> **Early version.** Names and pages may still change.

It is a program of its own. Your agents don't need it, and carry on when it isn't running.

New here? [This guide](../python/docs/start.md) goes from nothing to an agent that you chat with.

## Start

It isn't on PyPI yet. From a copy of this repository, in the `console` folder:

```sh
uv venv
uv pip install -e ../python -e .
source .venv/bin/activate
agentcrux-console
```

That opens the page. Its address stays the same, so you can bookmark it. Under **Projects**, choose
**Add project**, and open the folder of your program. Folders with workflows are marked. Start a
new program once, so that it has some.

The same from the command line, which also takes the file or URL that DBOS uses:

```sh
agentcrux-console add path/to/your/project
```

That shows your [workflows](../python/docs/workflows.md). For costs, times, and agents that run
outside a workflow, let your program send its traces too.

## Send traces

Install `agentcrux[otel]`, and pass `observability` to the model and to each agent:

```python
observability = get_observability_provider(
    ObservabilityLayerConfig(provider="otel", extra={"service_name": "shop"})
)
llm = get_llm_provider(
    LLMLayerConfig(
        provider="anthropic",
        model="claude-opus-5-6",
        pricing=Pricing(input=4, output=20),  # per million tokens
    ),
    observability=observability,
)
run = run_tools(llm, "Where is parcel 7?", [find_parcel], observability=observability)
observability.shutdown()  # at the end of the program, to send the rest
```

- **`service_name`** is the project. Use the name that `agentcrux-console list` shows, so that the
  costs end up with the right workflows.
- **The address** needs no setting, as the console listens where OpenTelemetry sends to by default.
  With another `--port`, set `traces_endpoint` and `logs_endpoint` as well.
- **Costs** need `pricing`. The console says so when some are missing. For another currency, start it
  with `--currency €`.
- **Prompts and replies** are left out unless you set `record_content=True`.

## What it shows

- **Approvals:** every question, from all projects, with what the run found so far. After you answer,
  you have five seconds to undo it.
- **History**, on the same page: the decisions you made here. The console can't tell who gave them.
- **Projects:** the workflows of each project, with a button to chat with them.
- **Chat:** write what you need, and a workflow runs with it. Approve in the chat, and read the
  reply. Programs decide which workflows can be started, see [below](#chat-with-a-workflow).
- **Runs:** search them, and open one to see its steps, the agents' messages and tool calls, and
  what each cost.
- **Overview and Cost:** success rate, failures, and spend by agent, model, project and run. Click a
  day, a failure or an expensive run to see what is behind it.
- **Theme:** light, dark, or the same as your computer.

## Chat with a workflow

Let the program offer it, and leave the program running:

```python
from agentcrux.dbos import agent_step, serve


@DBOS.workflow()
def handle_expense(expense, history=()):
    """Send an expense, such as: Taxi from the airport, 48 dollars."""
    return agent_step(llm, [*history, Message.user(expense)], tools, chats=chats).text


DBOS.launch()
serve(handle_expense)
```

- **For several workflows,** use `serve(one, two)`. Choose one under **Projects** or in a new chat.
- **Each message starts a run** with the message as its first argument. What it returns is the reply.
- **`history`** has the earlier messages of the chat. Leave it out if each message stands alone.
- **If the program isn't running,** the message waits until it is. You can take it back until then.
- **In a program that runs anyway,** such as a web server, call `offer()` instead of `serve()`.

## Good to know

- **An answer can release a payment.** The page only listens on this computer, and only opens with
  the address that the command prints. Keep that address to yourself.
  Whoever has it can also see the names of your folders.
- **Only add projects that you trust.** DBOS keeps its records in a form that can run code when it is
  read.
- **An answer is saved even if the project isn't running.** The run goes on once you start it.
- **"Not finished"** can mean that a run is busy, or that its program has stopped. DBOS doesn't
  record which.
- **Traces are sent every few seconds.** If a program is killed, its last seconds are lost. While the
  console isn't running, nothing is kept for it.
- **Traces are deleted after 30 days**, or after `--keep-days`. Workflows stay in their own project.
- **Costs of workflows** include what was spent before a crash, if their traces were sent. Without
  traces it's left out.
- **Messages of chats** are kept in `~/.agentcrux`, until you delete `console.db`.
- **Any program on this computer can send traces**, so don't take them as proof of anything.
- Its own files are in `~/.agentcrux`, or in the folder you name with `--home`.
