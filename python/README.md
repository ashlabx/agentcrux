# agentcrux

**AI agents that don't surprise you.** They ask before a risky step and before they spend more than you
allowed, and after a crash they don't quietly do things twice.

![A terminal: a new agent gets a lower spending limit in its config. It asks before it refunds an order, is killed while it pays, and asks what happened when it is started again](https://raw.githubusercontent.com/ashlabx/agentcrux/main/assets/demo.svg)

*A real recording, with a model that only pretends. You can [do the same](#start-here) in a minute, without
an account or a key.*

Describe an agent in a small file, and write what it can do as Python functions. It runs on your own
computer, with a local model or a vendor's.

| You decide | How |
| --- | --- |
| **What it may do alone** | With `approval = ["refund"]`, it shows you each refund and asks first |
| **What it may spend** | With `max_cost = 0.50`, it asks before a task goes on that has cost 50 cents |
| **What happens after a crash** | If it was cut off while paying, it asks you whether the payment went through |
| **Which files a tool can open** | With `@locked(reads=["~/invoices"])`, only those. macOS enforces it. Elsewhere it [only stops mistakes](https://github.com/ashlabx/agentcrux/blob/main/python/docs/tools.md#locking-a-tool-in) |
| **When a change is good enough** | `agentcrux test` checks what it does, without paying anyone |

**It can still be wrong,** as any model can. That's why it asks you first.

> **Early version.** It works, but updates may change how things are used, so your code may need
> small changes when you upgrade.

## Start here

You need Python 3.11 or later.

**1. Install agentcrux:**

```sh
pip install "agentcrux[dbos]"
```

**On a Mac** this often fails, as its Python is too old or doesn't allow it. Use
[uv](https://docs.astral.sh/uv/getting-started/installation/) instead, which also gets the right Python
for you:

```sh
brew install uv
uv venv --python 3.14
source .venv/bin/activate   # again in each new terminal
uv pip install "agentcrux[dbos]"
```

From then on, write `uv pip install` where this guide says `pip install`. uv works on Linux and Windows
too: install it as its page says, and on Windows the third line is `.venv\Scripts\activate`.

**2. Make an agent:**

```sh
agentcrux new support
cd support
```

**3. Decide what it may do.** Open `agentcrux.toml`. It starts like this, and the models come after it:

```toml
name = "support"
model = "demo"            # one of the [models] below: demo, claude or local
max_cost = 0.50           # ask me before a task costs more, in dollars
max_cost_per_day = 5.00   # and before everything together does, in a day

[agents.support]
about = "Say what is wrong with an order."
instructions = """
You help customers. First look up the order, and wait for the result.
Then refund broken items: exactly the price that you found.
"""
tools = ["find_order", "refund"]   # functions in tools.py
approval = ["refund"]              # ask me first
```

`approval` and the two limits are your rules, so change them as you like. What the agent can do is in
`tools.py`, as normal Python functions. This refund is only pretend:

```python
import time

from agentcrux import tool


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return f"Order {order}: a lamp for 19.90 dollars, delivered yesterday"


def refund(order: int, amount: float) -> str:
    """Pay money back for an order."""
    print("Paying...")
    time.sleep(10)  # stands in for a slow payment. Close the window now, and run it again
    return "Refunded"
```

**4. Talk to it** with `agentcrux run`, and ask for a refund. The model is only pretend too for now:
whatever you say, it goes through the same replies.

```text
You: Order 42 arrived broken. Please refund it.
[find_order]

support wants to run refund:
  order: 42
  amount: 19.9
Run it? [y]es, [n]o, [l]ater: y
Paying...
```

**5. Now pull the plug.** While it says `Paying...`, close the terminal window. Then run `agentcrux run`
again in the same folder:

```text
Going on with support-c7c13a: Order 42 arrived broken. Please refund it.

refund was interrupted, and may have run already:
  order: 42
  amount: 19.9
Did it? [y]es, [n]o, run it again, [s]kip it, [l]ater:
```

Nobody can know from here whether the money was sent, so it asks instead of guessing. `find_order` is
marked `repeatable`, so it would simply run again.

**6. Give it a real model.** Change `model = "demo"` to one of these:

| | First | Good to know |
| --- | --- | --- |
| `"local"` | Install [Ollama](https://ollama.com), then run `pip install "agentcrux[openai,dbos]"` and `ollama pull qwen3:1.7b` (1.4 GB) | Free, and nothing leaves your computer. An answer can take from half a minute to two minutes |
| `"claude"` | Run `pip install "agentcrux[anthropic,dbos]"`, and [sign in](#other-models) | Fast, but costs money. The file has a limit for that |

**Check the amount before you say yes.** A small model sometimes gets it wrong, and this question is there
to catch that. If it does, answer `n` and say what is wrong.

**7. Test it without paying anything.** This is in `tests.toml`:

```toml
[results]
refund = "Refunded"      # used instead of a real refund

[[tests]]
message = "Order 42 arrived broken. Please refund it."
calls.refund = {order = 42, amount = 19.9}
```

Run `agentcrux test` after each change:

```text
PASS  Order 42 arrived broken. Please refund it.
```

**Next:** a [larger example](https://github.com/ashlabx/agentcrux/tree/main/python/examples/support) with a handbook, a second agent and more tests,
[every setting](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-config.md), and [workflows](https://github.com/ashlabx/agentcrux/blob/main/python/docs/workflows.md) for fixed steps in
Python. These parts are experimental.

### If it doesn't work

| Message | What to do |
| --- | --- |
| `externally-managed-environment`, or `command not found: pip` | Install with uv, as in step 1 |
| `No matching distribution found for agentcrux[dbos]` | Your Python is older than 3.11. Install with uv, as in step 1 |
| `command not found: agentcrux`, or `No module named 'agentcrux'` | Run `source .venv/bin/activate` in this terminal |
| `couldn't connect to http://localhost:11434` | Start the Ollama app, or run `ollama serve` |
| `model 'qwen3:1.7b' not found` | Run `ollama pull qwen3:1.7b` |
| `needs the 'openai' extra`, or another one | Install it as in step 6, with the parts in brackets |
| `environment variable '...' is not set` | Set your API key, as below |

### Other models

Install the extra, and change `model` at the top of the file, or the `llm = ...` line in Python. The rest
stays the same. Agents in a file always need `dbos` too, as in `agentcrux[anthropic,dbos]`.

| Model | Install | In `agentcrux.toml` | In Python |
| --- | --- | --- | --- |
| Claude | `agentcrux[anthropic]` | `model = "anthropic:claude-opus-5-6"` | `LLMLayerConfig(provider="anthropic", model="claude-opus-5-6")` |
| OpenAI | `agentcrux[openai]` | `model = "openai:..."` | `LLMLayerConfig(provider="openai", model="...")` |
| Gemini | `agentcrux[gemini]` | `model = "gemini:..."` | `LLMLayerConfig(provider="gemini", model="...")` |
| Amazon Bedrock | `agentcrux[bedrock]` | `model = "bedrock:..."` | `LLMLayerConfig(provider="bedrock", model="...")` |

A program with a spending limit also needs to know [what a model costs](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-config.md#spending).

These cost money, and need credentials. For Claude:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

For OpenAI, set `OPENAI_API_KEY`. The [models page](https://github.com/ashlabx/agentcrux/blob/main/python/docs/models.md) has the others.

## Only Python, no files

You can also use each part from your own program. This one needs Ollama, as in step 6. Save it as `first.py`, and run `python first.py`:

```python
from agentcrux import LLMLayerConfig, get_llm_provider, run_tools, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather."""
    return "8 degrees and raining"


llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
run = run_tools(llm, "Do I need an umbrella in Oslo?", [get_weather])
print(run.text)
```

It prints something like "Yes, it's 8 degrees and raining in Oslo, so take an umbrella."

**Next:** [build an assistant](https://github.com/ashlabx/agentcrux/blob/main/python/docs/first-assistant.md) that answers from your own files, in about ten
minutes.

## Is it for you?

**Yes, if** you want agents on your own computer that can do real things, such as paying, sending or
deleting, while you keep control.

**Probably not, if** you need user accounts, hosting or a visual builder, as it has none of these. For a
large community and many ready-made connections, look at LangGraph or Pydantic AI.

## Tried on real questions

| | |
| --- | --- |
| [**Does my agent really answer from my files?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/test-your-agent.md) | Test any agent on questions with proof, and catch made-up quotes |
| [**Can I ask questions about my files without sending them anywhere?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/private-assistant.md) | An assistant that runs entirely on your computer |
| [**Which prompt or model is better, and what does it cost?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/compare-models.md) | Two versions side by side, on the same questions |

Each page shows a real run, and where it falls short.

## Guide

**Start**

- [Build your first assistant](https://github.com/ashlabx/agentcrux/blob/main/python/docs/first-assistant.md): from your own files, with a test, in about ten minutes

**Basics**

- [Models](https://github.com/ashlabx/agentcrux/blob/main/python/docs/models.md): Claude, OpenAI, Gemini, Bedrock and local ones
- [Tools](https://github.com/ashlabx/agentcrux/blob/main/python/docs/tools.md): let a model call your functions and MCP servers, and approve the risky ones
- [Seeing what it does](https://github.com/ashlabx/agentcrux/blob/main/python/docs/telemetry.md): logs, timings, tokens and cost

**What it knows**

- [Your documents](https://github.com/ashlabx/agentcrux/blob/main/python/docs/documents.md): answers from your files
- [Conversations](https://github.com/ashlabx/agentcrux/blob/main/python/docs/conversations.md): chats that can be continued, and don't grow too long
- [Memory](https://github.com/ashlabx/agentcrux/blob/main/python/docs/memory.md): facts kept from one chat to the next
- [Embeddings](https://github.com/ashlabx/agentcrux/blob/main/python/docs/embeddings.md): comparing texts by meaning

**Going further**

- [Evaluation](https://github.com/ashlabx/agentcrux/blob/main/python/docs/evaluation.md): test how well an agent answers
- [Tests from your documents](https://github.com/ashlabx/agentcrux/blob/main/python/docs/tests-from-documents.md): questions that a model writes and you approve
- [Teams](https://github.com/ashlabx/agentcrux/blob/main/python/docs/teams.md): agents that help each other, also on other computers
- [Programs from a config](https://github.com/ashlabx/agentcrux/blob/main/python/docs/apps.md): describe your agents in a file, and chat with them in the terminal
  (experimental)
- [Agent config](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-config.md): every setting of `agentcrux.toml`, with its default (experimental)
- [Tests for your agents](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-tests.md): what each agent must do, in a file next to its config (experimental)
- [Workflows](https://github.com/ashlabx/agentcrux/blob/main/python/docs/workflows.md): several steps that survive a crash, with agents among them (experimental)
- [Code execution](https://github.com/ashlabx/agentcrux/blob/main/python/docs/code-execution.md): let a model run Python in a Docker sandbox
- [How it is built](https://github.com/ashlabx/agentcrux/blob/main/python/docs/design.md): all layers and providers, and your own code before and after each call

There are also [short examples](https://github.com/ashlabx/agentcrux/tree/main/python/examples) to run
and change.

**Tested for real:** Claude, and local models in Ollama. OpenAI, Gemini and Bedrock have so far only
been tested with their SDKs against a local fake server. If you try one,
[tell us how it went](https://github.com/ashlabx/agentcrux/issues).

To report a problem or send a change, see the
[contributing guide](https://github.com/ashlabx/agentcrux/blob/main/CONTRIBUTING.md).

## License

[Apache 2.0](https://github.com/ashlabx/agentcrux/blob/main/python/LICENSE)
