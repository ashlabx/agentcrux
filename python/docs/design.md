# How it is built

## Layers

| Layer | Providers |
| --- | --- |
| `observability`: events and timed spans | `noop` (default), `stdlib`, `otel` |
| `llm`: chat, tools, streaming, structured output | `anthropic`, `openai`, `gemini`, `bedrock`, `fallback`, `mock` |
| `tools`: running functions and other agents for a model | `local`, `mcp`, `a2a`, `mock` |
| `conversations`: chats that can be continued later | `sqlite` (default), `in_memory` |
| `context`: keeping long chats within a size | `drop` (default), `summarize` |
| `memory`: facts kept across chats | `sqlite` (default), `in_memory` |
| `embedding`: comparing texts by meaning | `openai`, `gemini`, `bedrock`, `mock` |
| `code_execution`: running Python that a model wrote | `docker` (default), `mock` |
| `knowledge`: searching your own documents | `sqlite` (default), `in_memory` |
| `evaluation`: testing how well an agent answers | judges: `llm` (default), `mock` |
| `metrics`: counters, gauges, distributions | `noop` (default), `in_memory`, `stdlib`, `otel` |

Every layer has the same shape:

| File | Role |
| --- | --- |
| `base.py` | The abstract base class and its data types |
| `<name>_provider.py` | One implementation of that class |
| `factory.py` | `get_<layer>_provider(config)`, which picks a provider by name |
| `hooks.py` | Your own code before and after each call, in most layers. See [Hooks](#hooks) |

Three folders aren't layers:

| Folder | What it does |
| --- | --- |
| `workflows` | Agents in [workflows](workflows.md) of DBOS, which survive a crash |
| `app` | [Programs from a config](apps.md), built on `workflows` |
| `cli` | The `agentcrux` command, built on `app` and `evaluation` |

## Hooks

You can run your own code before and after each call, to log it, change it or stop it:

```python
import re

from agentcrux import Call
from agentcrux.memory import HookedMemoryProvider


def hide_numbers(call: Call) -> Call | None:
    if call.operation == "add":
        return call.replace(text=re.sub(r"\d{6,}", "[number]", call.arguments["text"]))


memory = HookedMemoryProvider(memory, before=hide_numbers)
```

| Layer | How |
| --- | --- |
| `memory`, `conversations`, `knowledge`, `embedding`, `code_execution`, judges | `Hooked...Provider(provider, before=..., after=...)`, as above |
| `llm` | `HookedLLMProvider`, whose hooks get the request and the response |
| `tools` | `before` and `after` in [`run_tools()`](tools.md) |
| `knowledge`, for the text of documents | `before_store` in `get_knowledge_provider()` |

- `before(call)` returns a changed call or None, or raises an error to stop it.
- `after(call, result, error)` returns a changed result or None. It also runs when a call fails.
- Hooks can be async functions if you use the async methods, except `before_store`.
- `before_store(source, sections)` returns the sections to keep, or raises `DocumentError` to refuse
  the document. After changing it, start a new knowledge file, as unchanged documents aren't read
  again.
- `context`, `metrics` and `observability` have no hooks. What `context` leaves of a conversation
  goes through the `llm` hooks.

Ground rules:

- **No identity or tenancy.** No API takes a user or tenant.
- **Small core.** Third-party SDKs are optional extras.
- **Runs locally by default.** Every layer has a provider that needs no server.

[All pages](README.md)
