# Agent config

> **Experimental.** Names and defaults may still change.

Everything that `agentcrux.toml` can contain. It needs a `model` and at least one agent:

```toml
model = "anthropic:claude-opus-5-6"

[agents.support]
instructions = "You help customers."
```

New to this? Start with [Programs from a config](apps.md), which builds one step by step.

**On this page:** [Full schema](#full-schema) · [Agent settings](#agent-settings) ·
[Instructions](#instructions) · [Approval](#approval) · [After a crash](#after-a-crash) ·
[Other agents](#other-agents) · [Data instead of text](#data-instead-of-text) ·
[Checks around tools](#checks-around-tools) · [Limits](#limits) · [App settings](#app-settings) ·
[Models](#models) · [Tools](#tools) · [Context](#context) · [Telemetry](#telemetry) ·
[Complete example](#complete-example)

## Full schema

All settings of an agent. Only the instructions are required.

```toml
[agents.NAME]
instructions = "..."         # What it should do. Or use instructions_file
# instructions_file = "x.md" # Take them from a text file instead
about = "..."                # What it is for
model = "..."                # Default: the model for all agents
tools = []                   # Functions in tools.py, and names from [tools]
agents = []                  # Other agents that it may give tasks to
approval = []                # Which functions must wait for a person
output = "Answer"            # A pydantic model in tools.py: answer with data, not text
before = "check_call"        # A function that can change or block each tool call
after = "clean_result"       # A function that can change each tool result
max_rounds = 10              # How often it may call its model for one task
timeout = 60                 # Seconds that each tool may take
max_result_chars = 50_000    # Longer tool results are shortened
parallel = true              # Whether its tools may run at the same time
record_content = false       # Also put tool inputs and results into telemetry
```

## Agent settings

These go under `[agents.NAME]`.

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `instructions` | text | | What the agent should do. Set this or `instructions_file`, not both |
| `instructions_file` | text | | A [text file with the instructions](#instructions) |
| `about` | text | | What it is for. Shown before a chat, and to agents that can ask it |
| `model` | text | | `provider:model`, or a name from [`[models]`](#models). By default, the app's model |
| `tools` | list | `[]` | Functions in `tools.py`, and names from [`[tools]`](#tools) |
| `agents` | list | `[]` | [Other agents](#other-agents) that it may give tasks to |
| `approval` | list | `[]` | Which of its functions [wait for a person](#approval) |
| `output` | text | | A pydantic model in `tools.py`, to [answer with data](#data-instead-of-text) |
| `before` | text | | A function in `tools.py` that runs [before each tool](#checks-around-tools) |
| `after` | text | | A function in `tools.py` that runs [after each tool](#checks-around-tools) |
| `max_rounds` | number | `10` | How often it may call its model for one task |
| `timeout` | number | `60` | Seconds that each tool may take |
| `max_result_chars` | number | `50_000` | Longer tool results are shortened |
| `parallel` | yes/no | `true` | Whether its tools may run at the same time |
| `record_content` | yes/no | `false` | Also put what goes into tools, and what comes out, into telemetry. It may be private |

A name that doesn't exist, or a misspelt setting, is reported when the program starts.

## Instructions

Short ones fit in the config. Put longer ones in a file next to it:

```toml
[agents.writer]
instructions_file = "writer.md"
```

## Approval

```toml
[agents.support]
instructions = "You help customers."
tools = ["find_order", "refund"]
approval = ["refund"]
```

The agent looks up orders by itself. Before each refund, it waits until you say yes, no or later. It
can wait for days, also if you restart the program.

- **Only your functions go in `approval`.** Tools from a server always wait, except for those that are
  [`trusted`](#mcp-servers).
- **The config can only add approvals.** A function marked `@tool(needs_approval=True)` always waits.
- **Without it, a function runs as soon as the model wants it.** Use it for whatever pays, sends or
  deletes.

## After a crash

Start the program again, and it goes on where it was. If a tool was running, it may have done its
work or not. The agent doesn't guess. It asks you what happened.

Tools that only look something up can simply run again. Mark a function with
`@tool(repeatable=True)`, and name those of a server in [`repeatable`](#mcp-servers).

## Other agents

```toml
[agents.researcher]
about = "Finds out what the handbook says about something"
instructions = "Answer only from the handbook."
tools = ["handbook"]

[agents.support]
instructions = "You help customers."
agents = ["researcher"]
```

- **The model decides** when to ask, and `about` tells it what for. The other agent must have one.
- **The other agent sees only its task,** not the conversation.
- **Agents can't ask each other in a circle.** The program doesn't start then.

For a fixed order of steps, write a [workflow](apps.md#several-steps-and-agents) in Python. The config
has no steps, conditions or loops.

## Data instead of text

With `output = "Answer"`, and this in `tools.py`:

```python
from pydantic import BaseModel


class Answer(BaseModel):
    text: str
    sure: bool
```

In a workflow, `app.agents.support(task)` then returns an `Answer`.

## Checks around tools

With `before = "check_call"` and `after = "clean_result"`, and this in `tools.py`:

```python
from agentcrux import ToolBlocked, ToolResult


def check_call(call):
    if call.name == "refund" and call.arguments["amount"] > 500:
        raise ToolBlocked("More than 500 dollars must be paid by hand")


def clean_result(call, result):
    return ToolResult(output=str(result.output).replace("Ada", "[name]"), error=result.error)
```

The agent is told why a call was blocked, and can go on.

## Limits

- **`max_rounds`** stops an agent that goes round in circles. The task then fails with an error.
- **`timeout`** is for each tool, not for the whole task. Waiting for a person doesn't count.
- **`max_result_chars`** keeps one large result from filling the conversation.

### Spending

```toml
model = "main"
max_cost = 0.50
max_cost_per_day = 5.00

[models.main]
provider = "anthropic"
model = "claude-opus-5-6"
pricing = {input = 4.00, output = 20.00}
```

- **`max_cost`** is for one task: a message in a chat, or one run of a workflow. It includes the other
  agents that are asked, and goes on counting after a pause or a crash.
- **`max_cost_per_day`** is for the whole program, since midnight, tests included.
- **At the limit, it asks you** before it calls the model again:

  ```text
  support has spent 0.5012 on this task, and has reached the limit.
  Go on for another 0.5? [y]es, [n]o, [l]ater:
  ```

  After a yes it goes on where it was, and repeats nothing. After a no the task fails. Until you
  answer, it waits, also if you restart the program.
- **Where nobody can be asked,** it fails with a `CostLimitError`: in `agentcrux test`, and when your
  own code calls a model in a step.
- **It can go a little over.** What a reply costs is known only when it is there, and several agents may
  be working at the same time.
- **You give the prices.** Every model that is used needs [`pricing`](#models), or the program doesn't
  start. For one on your own computer, set both prices to 0. The currency is yours to choose.
- **Not counted:** [embeddings](#search-by-meaning), what tools cost, and replies that are broken off.
  So also set a limit in your vendor's account, if it has one.

What was spent is kept in `spending.db`.

## App settings

These go at the top of the file, before the first `[section]`, or are sections of their own.

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | text | required | For all agents: `provider:model`, or a name from `[models]` |
| `name` | text | | The program's name. By default, its folder's |
| `max_cost` | number | | [Ask before a task goes on](#spending) that has cost this much |
| `max_cost_per_day` | number | | [Ask before anything goes on](#spending) once the program has cost this much today |
| `agents` | sections | required | `[agents.NAME]`: [the agents](#agent-settings) |
| `models` | sections | | `[models.NAME]`: [models with settings](#models) |
| `tools` | sections | | `[tools.NAME]`: [servers, documents, memory and code](#tools) |
| `context` | section | | [What to do with long conversations](#context). By default, they are sent whole |
| `metrics` | section | | [Where to send totals](#telemetry). By default, nowhere |
| `observability` | section | | [Where to send traces](#telemetry). By default, to port 4318 on this computer, while something listens there |

To try another model for a while, set the environment variable `AGENTCRUX_MODEL`. All agents then
use it.

## Models

Give a model a name of your own to add settings, such as prices:

```toml
model = "main"

[models.main]
provider = "anthropic"
model = "claude-opus-5-6"
pricing = {input = 4.00, output = 20.00}
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `provider` | text | required | `anthropic`, `openai`, `gemini`, `bedrock` or `fallback` |
| `model` | text | | The vendor's name for the model |
| `api_key_env` | text | | The environment variable with the key. By default, the vendor's usual one |
| `base_url` | text | | Another address, such as that of a [local model](models.md#local-models) |
| `max_tokens` | number | | The longest reply |
| `max_retries` | number | `2` | How often to try again when the vendor can't be reached |
| `timeout` | number | | Seconds to wait for the vendor |
| `pricing` | table | | Prices for a million tokens: `input`, `output`, `cache_read`, `cache_write` |
| `record_content` | yes/no | `false` | Also put prompts and replies into telemetry. They may be private |
| `request_options` | table | | More arguments for the vendor's API |
| `extra` | table | | Settings that only one provider has |
| `providers` | list | `[]` | For `fallback`: the models to try, in order |

With a fallback, the second model answers when the first can't be reached:

```toml
[models.main]
provider = "fallback"
providers = [
    {provider = "anthropic", model = "claude-opus-5-6"},
    {provider = "openai", model = "qwen3:1.7b", base_url = "http://localhost:11434/v1"},
]
```

**Keys never go in this file.** They come from the environment. See [Models](models.md).

## Tools

An agent's `tools` can name functions in `tools.py`, and these sections:

| `provider` | What it offers |
| --- | --- |
| [`mcp`](#mcp-servers) | The tools of an MCP server |
| [`a2a`](#agents-on-other-computers) | An agent on another computer |
| [`documents`](#documents) | A search in a folder |
| [`memory`](#memory) | Facts kept from one chat to the next |
| [`code`](#code) | Python in a Docker container |

### MCP servers

```toml
[tools.files]
provider = "mcp"
command = ["npx", "-y", "@modelcontextprotocol/server-filesystem", "./reports"]
trusted = ["read_text_file"]
repeatable = ["read_text_file"]

[tools.tickets]
provider = "mcp"
url = "https://tickets.example.com/mcp"
headers = {Authorization = "Bearer ${TICKETS_TOKEN}"}
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `command` | list | | Starts a server on this computer. Set this or `url`, not both |
| `env` | table | | Environment variables for the command. It doesn't see your others, except basic ones |
| `cwd` | text | | The folder to start it in |
| `url` | text | | The address of a server that already runs |
| `headers` | table | | Sent with every request to `url`, such as to sign in |
| `only` | list | | The tools to offer. By default, all |
| `trusted` | list | `[]` | Tools that may run without a person's yes. All others wait |
| `repeatable` | list | `[]` | Tools that may simply run again after a crash |
| `prefix` | text | | Put before each tool's name, for two servers with a tool of the same name |
| `connect_timeout` | number | `30` | Seconds to wait for a connection |

`${TICKETS_TOKEN}` is replaced by that environment variable. This works for MCP and A2A servers only.

### Agents on other computers

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `url` | text | required | The agent's address, or that of its card if it ends in `.json` |
| `headers` | table | | Sent with every request, such as to sign in |
| `name` | text | | The tool's name. By default, the agent's own |
| `trusted` | yes/no | `false` | Whether it may be given tasks without a person's yes |
| `also_allow` | list | `[]` | Other addresses that requests may go to. By default, only that of `url` |
| `timeout` | number | `600` | Seconds that a task may take |
| `connect_timeout` | number | `30` | Seconds to wait for a connection |

### Documents

```toml
[tools.handbook]
provider = "documents"
folder = "handbook"
about = "The staff handbook"
```

The agent gets a tool named after the section, here `search_handbook`.

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `folder` | text | required | Read when the program starts, and after that only what has changed |
| `about` | text | | What the documents are, so that the model knows when to search |
| `limit` | number | `6` | How many passages a search returns |
| `model` | text | | What reads scans and pictures. By default, they are skipped |
| `embedding` | table | | [Search by meaning](#search-by-meaning). By default, by word |
| `path` | text | | The file that keeps the index. By default, the section's name and `.db` |

### Memory

```toml
[tools.notes]
provider = "memory"
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `save` | text | `"ask"` | Whether the model may save something: `ask` a person first, `always` or `never` |
| `embedding` | table | | [Search by meaning](#search-by-meaning). By default, by word |
| `path` | text | `"memories.db"` | The file that keeps the memories |

Everybody who uses the program shares the same memories.

### Search by meaning

By default, documents and memories are found by their words. With an [embedding
model](embeddings.md), they are also found by what they mean:

```toml
[tools.handbook]
provider = "documents"
folder = "handbook"

[tools.handbook.embedding]
provider = "openai"
model = "text-embedding-3-small"
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `provider` | text | required | `openai`, `gemini` or `bedrock` |
| `model` | text | | The vendor's name for the model |
| `dimensions` | number | | How many numbers each vector has, for models that let you choose |
| `query_prefix` | text | | Put before each search. Many local models need this, and say so in their documentation |
| `text_prefix` | text | | Put before each text that is searched |
| `api_key_env` | text | | The environment variable with the key. By default, the vendor's usual one |
| `base_url` | text | | Another address, such as that of a local model |
| `max_retries` | number | `2` | How often to try again when the vendor can't be reached |
| `timeout` | number | | Seconds to wait for the vendor |
| `price` | number | | The price of a million tokens, to know the cost |
| `request_options` | table | | More arguments for the vendor's API |
| `extra` | table | | Settings that only one provider has |

### Code

```toml
[tools.python]
provider = "code"
files = ["sales.csv"]
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `files` | list | `[]` | Files that the code can read. It sees no others of yours |
| `save_to` | text | | A folder for the files it makes. By default, they are thrown away |
| `needs_approval` | yes/no | | By default, only if the code can use the internet |
| `image` | text | `"python:3.14-slim"` | The Docker image. One of your own can add packages |
| `network` | yes/no | `false` | Whether it can use the internet, and your local network |
| `timeout` | number | `30` | Seconds that a run may take |
| `memory_mb` | number | `512` | Memory for a run, including the files it writes |
| `disk_mb` | number | `256` | How much of that memory files may take up |
| `cpus` | number | `1` | How many processors it may use |
| `max_output_bytes` | number | `40_000` | Of a longer output, only the start and the end are kept |

## Context

```toml
[context]
max_tokens = 100_000
```

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `max_tokens` | number | required | Shorten a conversation that is longer. It is estimated, so stay well below the model's limit |
| `provider` | text | `"drop"` | `drop` leaves out the oldest messages, `summarize` lets a model sum them up |
| `keep_tokens` | number | | How long it may be afterwards. By default, half of `max_tokens` |
| `model` | text | | What writes the summaries. By default, the agent's own model |

What is saved on disk stays whole.

## Telemetry

`[metrics]` and `[observability]` take the same settings:

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `provider` | text | `"noop"` | `otel` for OpenTelemetry, `stdlib` for Python's logging, `noop` for nothing |
| `level` | text | `"INFO"` | Leave out what is less important than this |
| `extra` | table | | Settings that only one provider has, as in [Telemetry](telemetry.md) |

## Complete example

You can also find it in [`examples/support`](../examples/support), with some files and tests.

`agentcrux.toml`:

```toml
name = "support"
model = "main"

[models.main]
provider = "anthropic"
model = "claude-opus-5-6"
pricing = {input = 4.00, output = 20.00}

[context]
max_tokens = 100_000

[tools.handbook]
provider = "documents"
folder = "handbook"
about = "The staff handbook"

[tools.notes]
provider = "memory"

[agents.researcher]
about = "Finds out what the handbook says about something"
instructions = "Answer only from the handbook."
tools = ["handbook"]

[agents.support]
about = "Ask about an order."
instructions = """
You help customers. Check the rules before you refund something.
"""
tools = ["find_order", "refund", "notes"]
agents = ["researcher"]
approval = ["refund"]
before = "check_call"
max_rounds = 15
```

`tools.py`:

```python
from agentcrux import ToolBlocked, tool

ORDERS = {
    42: "a lamp for 19.90 dollars, delivered yesterday",
    43: "a clock for 25 dollars, delivered on Monday this week",
    44: "a chandelier for 900 dollars, delivered yesterday",
}


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return f"Order {order}: {ORDERS.get(order, 'not found')}"


def refund(order: int, amount: float) -> str:
    """Pay money back for an order."""
    return "Refunded"


def check_call(call):
    if call.name == "refund" and call.arguments["amount"] > 500:
        raise ToolBlocked("More than 500 dollars must be paid by hand")
```

Put your files in a folder `handbook`, and start it with `agentcrux run`. To check that it does what
it should, write some [tests](agent-tests.md).

[Programs from a config](apps.md) · [Workflows](workflows.md) · [All pages](README.md)
