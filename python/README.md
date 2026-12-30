# agentcrux

**Describe your AI agents in a file, and run them on your own computer.** You mark what is risky,
and they ask you before they do it. If the program crashes halfway through a payment, they ask you what
happened instead of simply paying again. Every model call, tool call, token and cost can be recorded,
with no extra service to run.

> **Early version.** It works, but updates may change how things are used, so your code may need
> small changes when you upgrade.

## What it looks like

This is `agentcrux.toml`:

```toml
name = "support"
model = "anthropic:claude-opus-5-6"

[tools.handbook]             # search the files in this folder
provider = "documents"
folder = "handbook"

[agents.support]
instructions = "You help customers. Check the handbook before you refund something."
tools = ["handbook", "find_order", "refund"]   # the last two are Python functions in tools.py
approval = ["refund"]        # ask me first
```

Install it with what this example needs. If `pip` refuses, [use uv](#start-here):

```sh
pip install "agentcrux[anthropic,dbos]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Then `agentcrux run` starts a chat in the terminal:

```text
You: Order 42 arrived broken. Please refund it.

support wants to run refund:
  order: 42
  amount: 19.9
Run it? [y]es, [n]o, [l]ater: y

support: I've refunded the full 19.90 dollars for order 42. I'm sorry that it arrived broken.
```

`agentcrux test` checks what your agents do, without paying or sending anything:

```toml
[results]
refund = "Refunded"          # what the test uses instead of a real refund

[[tests]]
message = "Order 42 arrived broken. Please refund it."
calls.refund = {order = 42, amount = 19.9}
```

**Try it:** [the whole example](https://github.com/ashlabx/agentcrux/tree/main/python/examples/support) ·
[every setting](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-config.md) · [tests](https://github.com/ashlabx/agentcrux/blob/main/python/docs/agent-tests.md). This part is
experimental. You can also use everything from plain Python, as below.

## What you can do with it

| | |
| --- | --- |
| [**Does my agent really answer from my files?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/test-your-agent.md) | Test any agent on questions with proof, and catch made-up quotes |
| [**Can I ask questions about my files without sending them anywhere?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/private-assistant.md) | An assistant that runs entirely on your computer |
| [**Which prompt or model is better, and what does it cost?**](https://github.com/ashlabx/agentcrux/blob/main/python/docs/use-cases/compare-models.md) | Two versions side by side, on the same questions |

Each page shows a real run, and where it falls short.

## Start here

This agent runs entirely on your computer. You need Python 3.11 or later and
[Ollama](https://ollama.com), but no account or API key.

**1. Install agentcrux:**

```sh
pip install "agentcrux[openai]"   # Ollama speaks OpenAI's API
```

**On a Mac** that often fails, as its Python is too old or doesn't allow it. Use
[uv](https://docs.astral.sh/uv/getting-started/installation/) instead, which also gets the right Python
for you:

```sh
brew install uv
uv venv --python 3.14
source .venv/bin/activate   # again in each new terminal
uv pip install "agentcrux[openai]"
```

From then on, write `uv pip install` where this guide says `pip install`. uv works on Linux and Windows
too: install it as its page says, and on Windows the third line is `.venv\Scripts\activate`.

Then download a small model (1.4 GB):

```sh
ollama pull qwen3:1.7b
```

**2. Save this as `first.py`:**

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

**3. Run it** with `python first.py`. It can take up to a minute, and prints something like:

```text
Yes, it's 8 degrees and raining in Oslo, so take an umbrella.
```

The model asked for `get_weather`, agentcrux ran it, and the model answered from the result.

**Next:** [build an assistant](https://github.com/ashlabx/agentcrux/blob/main/python/docs/first-assistant.md)
that answers from your own files, in about ten minutes.

### If it doesn't work

| Message | What to do |
| --- | --- |
| `externally-managed-environment`, or `command not found: pip` | Install with uv, as in step 1 |
| `No matching distribution found for agentcrux[openai]` | Your Python is older than 3.11. Install with uv, as in step 1 |
| `No module named 'agentcrux'` | Run `source .venv/bin/activate` in this terminal |
| `couldn't connect to http://localhost:11434` | Start the Ollama app, or run `ollama serve` |
| `model 'qwen3:1.7b' not found` | Run `ollama pull qwen3:1.7b` |
| `needs the 'openai' extra` | Install it as in step 1, with the part in brackets |
| `environment variable '...' is not set` | Set your API key, as below |

### Other models

Install the extra, and change the `llm = ...` line. The rest stays the same.

| Model | Install | Config |
| --- | --- | --- |
| Claude | `agentcrux[anthropic]` | `LLMLayerConfig(provider="anthropic", model="claude-opus-5-6")` |
| OpenAI | `agentcrux[openai]` | `LLMLayerConfig(provider="openai", model="...")` |
| Gemini | `agentcrux[gemini]` | `LLMLayerConfig(provider="gemini", model="...")` |
| Amazon Bedrock | `agentcrux[bedrock]` | `LLMLayerConfig(provider="bedrock", model="...")` |

These cost money, and need credentials. For Claude:

```sh
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

For OpenAI, set `OPENAI_API_KEY`. The [models page](https://github.com/ashlabx/agentcrux/blob/main/python/docs/models.md) has the others.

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
