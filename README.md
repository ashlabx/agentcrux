# agentcrux

[![PyPI](https://img.shields.io/pypi/v/agentcrux)](https://pypi.org/project/agentcrux/)
[![Build](https://img.shields.io/github/actions/workflow/status/ashlabx/agentcrux/python.yml?branch=main&label=build)](https://github.com/ashlabx/agentcrux/actions/workflows/python.yml)
[![Coverage](https://img.shields.io/badge/coverage-95%25%2B-brightgreen)](https://github.com/ashlabx/agentcrux/actions/workflows/python.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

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

**Try it:** [the whole example](python/examples/support) ·
[every setting](python/docs/agent-config.md) · [tests](python/docs/agent-tests.md). This part is
experimental. You can also use everything from plain Python, as below.

## What you can do with it

| | |
| --- | --- |
| [**Does my agent really answer from my files?**](python/docs/use-cases/test-your-agent.md) | Test any agent on questions with proof, and catch made-up quotes |
| [**Can I ask questions about my files without sending them anywhere?**](python/docs/use-cases/private-assistant.md) | An assistant that runs entirely on your computer |
| [**Which prompt or model is better, and what does it cost?**](python/docs/use-cases/compare-models.md) | Two versions side by side, on the same questions |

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

**Next:** [build an assistant](python/docs/first-assistant.md) that answers from your own files, in about
ten minutes.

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

For OpenAI, set `OPENAI_API_KEY`. The [models page](python/docs/models.md) has the others.

## What's in it

Use only the parts you need. Each one works on its own.

| | |
| --- | --- |
| [**Models**](python/docs/models.md) | Claude, OpenAI, Gemini, Amazon Bedrock and [local models](python/docs/models.md#local-models), with streaming, structured output and fallbacks |
| [**Tools**](python/docs/tools.md) | Python functions and MCP servers, with approval for the risky ones |
| [**Teams**](python/docs/teams.md) | Agents that give work to other agents, in your program or [on other computers](python/docs/teams.md#agents-on-other-computers) through A2A |
| [**Programs from a config**](python/docs/apps.md) | Describe agents in a file, chat with them in the terminal, and approve what they do (experimental). [All settings](python/docs/agent-config.md) |
| [**Tests for your agents**](python/docs/agent-tests.md) | Write down what each agent must do and must not do, and check it without doing harm (experimental) |
| [**Workflows**](python/docs/workflows.md) | Several steps, with agents among them, that go on after a crash without doing things twice (experimental) |
| [**Code execution**](python/docs/code-execution.md) | Python that a model wrote, run in a Docker sandbox without access to your files or the internet |
| [**Conversations**](python/docs/conversations.md) | Saved chats that can be continued later |
| [**Long chats**](python/docs/conversations.md#long-conversations) | Older messages are dropped or summarized to stay within a size |
| [**Memory**](python/docs/memory.md) | Facts kept from one chat to the next, found by word or by meaning |
| [**Your documents**](python/docs/documents.md) | Search PDF, Word, Excel, PowerPoint, web pages, scans and more, and see where each answer came from |
| [**Evaluation**](python/docs/evaluation.md) | Test how well an agent answers, and compare prompts or models |
| [**Tests from your documents**](python/docs/tests-from-documents.md) | A model writes test questions with proof from your files, you approve them, and any agent can be tested on them |
| [**Embeddings**](python/docs/embeddings.md) | Comparing texts by meaning |
| [**Observability and metrics**](python/docs/telemetry.md) | Logs, timings, tokens and cost, as JSON lines or through OpenTelemetry |

Chats, memories and the text of your documents are stored in SQLite files on your computer. What you
send to a vendor's model goes to that vendor.

**Tested for real:** Claude, and local models in Ollama. OpenAI, Gemini and Bedrock have so far
only been tested with their SDKs against a local fake server. If you try one,
[tell us how it went](https://github.com/ashlabx/agentcrux/issues).

## Learn more

- [Build your first assistant](python/docs/first-assistant.md)
- [Guide](python/docs/README.md): a page for each part
- [Examples](python/examples): short programs to run and change
- [Releases](https://github.com/ashlabx/agentcrux/releases): what changed
- [Contributing](CONTRIBUTING.md): how to report a problem or send a change
- [Security](SECURITY.md): how to report a vulnerability, and what to know

## License

[Apache 2.0](LICENSE)
