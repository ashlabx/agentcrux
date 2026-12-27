# agentcrux

[![PyPI](https://img.shields.io/pypi/v/agentcrux)](https://pypi.org/project/agentcrux/)
[![Build](https://img.shields.io/github/actions/workflow/status/ashlabx/agentcrux/python.yml?branch=main&label=build)](https://github.com/ashlabx/agentcrux/actions/workflows/python.yml)
[![Coverage](https://img.shields.io/badge/coverage-95%25%2B-brightgreen)](https://github.com/ashlabx/agentcrux/actions/workflows/python.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)

Build AI agents in Python on your own computer, and see what they do: every model call, tool
call, token and cost can be recorded, with no extra service to run.

> **Early version.** It works, but updates may change how things are used, so your code may need
> small changes when you upgrade.

## Try it

This agent runs entirely on your computer, with a model in [Ollama](https://ollama.com). It needs
Python 3.11 or later, and no API key.

```sh
pip install 'agentcrux[openai]'   # Ollama speaks OpenAI's API
ollama pull qwen3:1.7b
```

```python
from agentcrux import (
    LLMLayerConfig,
    MetricsLayerConfig,
    get_llm_provider,
    get_metrics_provider,
    run_tools,
    tool,
)


@tool
def get_weather(city: str) -> str:
    """Get the current weather."""
    return "8 degrees and raining"


metrics = get_metrics_provider(MetricsLayerConfig(provider="in_memory"))
llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1"),
    metrics=metrics,
)

run = run_tools(llm, "Do I need an umbrella in Oslo?", [get_weather], metrics=metrics)
print(run.text)
print(metrics.snapshot()["counters"])
```

To use Claude instead, install `agentcrux[anthropic]`, set `ANTHROPIC_API_KEY` and change the
config to `LLMLayerConfig(provider="anthropic", model="claude-opus-5-6")`. The rest stays the
same.

## What's in it

Use only the parts you need. Each one works on its own.

| | |
| --- | --- |
| [**Models**](python/README.md#talking-to-a-model) | Claude, OpenAI, Gemini, Amazon Bedrock and [local models](python/README.md#local-models), with streaming, structured output and fallbacks |
| [**Tools**](python/README.md#giving-a-model-tools) | Python functions and MCP servers, with approval for the risky ones |
| [**Teams**](python/README.md#agents-that-help-each-other) | Agents that give work to other agents, in your program or [on other computers](python/README.md#agents-on-other-computers) through A2A |
| [**Code execution**](python/README.md#code-execution) | Python that a model wrote, run in a Docker sandbox without access to your files or the internet |
| [**Conversations**](python/README.md#saving-conversations) | Saved chats that can be continued later |
| [**Long chats**](python/README.md#long-conversations) | Older messages are dropped or summarized to stay within a size |
| [**Memory**](python/README.md#remembering-across-conversations) | Facts kept from one chat to the next, found by word or by meaning |
| [**Your documents**](python/README.md#searching-your-documents) | Search PDF, Word, Excel, PowerPoint, web pages, scans and more, and see where each answer came from |
| [**Evaluation**](python/README.md#testing-how-well-an-agent-answers) | Test how well an agent answers, and compare prompts or models |
| [**Embeddings**](python/README.md#comparing-texts-by-meaning) | Comparing texts by meaning |
| [**Observability and metrics**](python/README.md#quickstart) | Logs, timings, tokens and cost, as JSON lines or through OpenTelemetry |

Chats, memories and the text of your documents are stored in SQLite files on your computer. What you send to a vendor's model
goes to that vendor.

**Tested for real:** Claude, and local models in Ollama. OpenAI, Gemini and Bedrock have so far
only been tested with their SDKs against a local fake server. If you try one,
[tell us how it went](https://github.com/ashlabx/agentcrux/issues).

## Learn more

- [Guide](python/README.md): how each part works
- [Examples](python/examples): short programs to run and change
- [Releases](https://github.com/ashlabx/agentcrux/releases): what changed
- [Contributing](CONTRIBUTING.md): how to report a problem or send a change
- [Security](SECURITY.md): how to report a vulnerability, and what to know

## License

[Apache 2.0](LICENSE)
