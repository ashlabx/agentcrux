# Programs from a config

> **Experimental.** Names and behaviour may still change.

Describe your agents in `agentcrux.toml`, write what they can do as functions in `tools.py`, and
chat with them in the terminal. Runs survive a crash, and risky tools wait for you.

```sh
pip install "agentcrux[anthropic,dbos,otel]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

This is for Claude. For another model, see [Models](models.md) for its extra and its key.

## One agent

`agentcrux.toml`:

```toml
name = "expenses"
model = "anthropic:claude-opus-5-6"

[agents.expense_agent]
about = "Send an expense, such as: Taxi from the airport, 48 dollars."
instructions = """
You handle expenses. Read the policy first. If the expense is within it, call pay_back.
If the category or the amount is missing, ask for it.
"""
tools = ["read_policy", "pay_back"]
approval = ["pay_back"]
```

`tools.py`:

```python
def read_policy(category: str) -> str:
    """Look up the rule for a category: taxi, meal or hotel."""
    return {"taxi": "Up to 60 dollars."}.get(category, "No rule. Do not pay this.")


def pay_back(amount: float, reason: str) -> str:
    """Pay the money back to the employee."""
    return "Paid"
```

Start it with `agentcrux run` in that folder:

```text
expense_agent: Send an expense, such as: Taxi from the airport, 48 dollars.
Press Ctrl-C to stop.

You: Taxi from the airport, 48 dollars

expense_agent wants to run pay_back:
  amount: 48.0
  reason: "Taxi from the airport"
Run it? [y]es, [n]o, [l]ater: y

expense_agent: Your taxi for 48 dollars is within the limit, and has been paid back.
```

If the program stops halfway, start it again. It goes on where it was. If a tool may have run
already, it asks you what happened, unless the tool is marked `@tool(repeatable=True)`.

## Several steps and agents

Add a `workflow.py`. It is normal Python, so use `if` and loops as usual:

```python
from agentcrux.app import App, run_once

app = App.from_config()


@run_once(needs_approval=True)
def publish(text): ...


@app.workflow
def handle_incident(report):
    """Report an outage, such as: Customers can't pay."""
    findings = app.together(app.agents.log_analyst, app.agents.metrics_analyst, task=report)
    text = app.agents.writer("\n".join(findings))
    publish(text)
    return text
```

| To | Use |
| --- | --- |
| Give an agent a task | `app.agents.writer(task)` |
| Get data instead of text | `app.agents.lead(task, output=Diagnosis)`, with a pydantic model |
| Ask several agents at the same time | `app.together(one, two, task=task)` |
| Give one agent several tasks at the same time | `app.each(agent, tasks)` |
| Keep a function's result | `@app.step` |
| Do something that mustn't happen twice | `@run_once` |
| Ask a person first | `@run_once(needs_approval=True)` |

Examples:

- [refund](../examples/refund): one agent between other steps. You can crash it yourself
- [complaint](../examples/complaint): six agents, one refund to approve, and a reply that is
  reviewed until it is good
- [incident](../examples/incident): ten agents find out why a shop is down, and try fixes until it
  works again

## The config

| Setting | Meaning |
| --- | --- |
| `name` | The program's name. By default, its folder's |
| `model` | For all agents: `provider:model`, or a name from `models` |
| `[models.fast]` | A model with settings, such as `pricing`, or with [others to fall back on](#a-second-model-when-the-first-fails) |
| `[agents.NAME]` | An agent, as below |
| `[tools.NAME]` | Tools from [a server](#tools-from-a-server), or to use [documents, memories and code](#documents-memories-and-code) |
| `[context]` | [Shorten long conversations](#long-conversations) |
| `[metrics]`, `[observability]` | Where to send totals and traces, as in [Telemetry](telemetry.md) |

An agent needs `instructions` or `instructions_file`. The rest is up to you:

| Setting | Meaning |
| --- | --- |
| `instructions_file` | A text file with the instructions, such as `"writer.md"` |
| `about` | What to send it. This is shown before a chat |
| `model` | If it shouldn't use the one for all agents |
| `tools` | Functions in `tools.py`, and names from `[tools]` |
| `agents` | [Other agents](#agents-that-ask-each-other) that it may give tasks to |
| `approval` | Which of those functions must wait for a person |
| `output` | A pydantic model in `tools.py`. The agent then answers with one, instead of with text |
| `before`, `after` | Functions in `tools.py` that run [around each tool](#checks-around-each-tool) |
| `max_rounds` | How often it may call its model for one task. By default, 10 |
| `timeout` | Seconds that each tool may take. By default, 60 |
| `max_result_chars` | Longer results of tools are shortened. By default, 50,000 |
| `parallel` | `false` runs its tools one after the other |
| `record_content` | `true` also puts what goes into tools, and what comes out, into telemetry |

- **Another model for a while:** set `AGENTCRUX_MODEL`, such as to `fast`. All agents then use it.
- **Keys** don't belong in this file. They come from the environment.
- **Approval** can only be added here. A tool with `needs_approval=True` in the code always waits.

### Tools from a server

Agents can use the tools of [MCP servers](tools.md#tools-from-mcp-servers), and give tasks to
[agents on other computers](teams.md#agents-on-other-computers):

```toml
[tools.files]
provider = "mcp"
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "./reports"]
only = ["read_text_file", "write_file"]
trusted = ["read_text_file"]
repeatable = ["read_text_file"]

[tools.tickets]
provider = "mcp"
url = "https://tickets.example.com/mcp"
headers = {Authorization = "Bearer ${TICKETS_TOKEN}"}

[agents.clerk]
instructions = "You help with tickets."
tools = ["files", "tickets"]
```

- **They all wait for a person**, except for those in `trusted`. For `provider = "a2a"`, that is
  `true` or `false`.
- **`repeatable`** names those that may simply run again after a crash. About the others it asks you
  what happened.
- **`${TICKETS_TOKEN}`** is replaced by that environment variable. This works only in `[tools]`.
- **Two servers with a tool of the same name** need a `prefix`, such as `prefix = "files_"`.
- They need the `mcp` or the `a2a` extra.

### Documents, memories and code

```toml
[tools.handbook]
provider = "documents"
folder = "handbook"
about = "The staff handbook"

[tools.notes]
provider = "memory"

[tools.python]
provider = "code"
files = ["sales.csv"]

[agents.clerk]
instructions = "You help the staff."
tools = ["handbook", "notes", "python"]
```

| `provider` | What an agent can do | Settings |
| --- | --- | --- |
| `documents` | [Search the files](documents.md) in `folder`. The tool is named after the section, here `search_handbook` | `about`, `limit`, `embedding`, `path`, and `model` to read scans |
| `memory` | [Remember things](memory.md) across conversations. You approve what it saves | `save`, `embedding`, `path` |
| `code` | [Run Python](code-execution.md) in a Docker container, without access to anything but `files` | `save_to`, `needs_approval`, and those in the page about it |

- **Documents** are read when the program starts, and after that only if they have changed. The first
  time can take a while. Files that can't be read are named.
- **Everybody who uses the program** shares the same memories.

### Agents that ask each other

```toml
[agents.researcher]
about = "Finds out what the handbook says about something"
instructions = "Answer only from the handbook."
tools = ["handbook"]

[agents.support]
instructions = "You help customers."
tools = ["refund"]
agents = ["researcher"]
approval = ["refund"]
```

- **The model decides** when to ask. For fixed steps, use a [workflow](#several-steps-and-agents).
- **`about`** tells it what the other agent is for.
- **The other agent sees only the task,** not the conversation, and starts afresh each time.
- **It can wait for you and survives a crash,** like any other. If it fails, the first agent is told.

### Long conversations

By default, a conversation is always sent whole, until it is too long for the model. This leaves
out the oldest messages before that:

```toml
[context]
max_tokens = 100_000
```

With `provider = "summarize"`, a model sums them up instead. `model = "fast"` says which one. What
is saved stays whole. See [Conversations](conversations.md#long-conversations).

### A second model when the first fails

```toml
model = "main"

[models.main]
provider = "fallback"
providers = [
    {provider = "anthropic", model = "claude-opus-5-6"},
    {provider = "openai", model = "qwen3:1.7b", base_url = "http://localhost:11434/v1"},
]
```

The second one here is a [local model](models.md#local-models).

### Checks around each tool

With `before = "check_limit"` and `after = "hide_names"`, in `tools.py`:

```python
from agentcrux import ToolBlocked, ToolResult


def check_limit(call):
    if call.name == "pay_back" and call.arguments["amount"] > 500:
        raise ToolBlocked("More than 500 dollars must be paid by hand")


def hide_names(call, result):
    return ToolResult(output=str(result.output).replace("Ada", "[name]"), error=result.error)
```

## Good to know

- **After you change `workflow.py`,** unfinished runs don't go on, as their steps may differ. The
  program names them when it starts. Changes to the config don't have this effect.
- **Traces** go to an OpenTelemetry collector or viewer on this computer (OTLP over HTTP, port 4318)
  while one listens there, and are dropped otherwise. To send them elsewhere, add an
  `[observability]` section, as in [Telemetry](telemetry.md).
- **Without a terminal**, such as in the background, `agentcrux run` doesn't chat. It waits for other
  programs, which [start the workflows](workflows.md#starting-from-another-program).
- **The class behind `output`** should only have simple fields, lists and other such classes.
