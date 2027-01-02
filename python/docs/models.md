# Talking to a model

```sh
pip install "agentcrux[anthropic]"   # or openai, gemini, bedrock
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

On a Mac, or if `pip` refuses, [install it with uv](../README.md#start-here).

```python
from pydantic import BaseModel

from agentcrux import LLMLayerConfig, get_llm_provider

llm = get_llm_provider(LLMLayerConfig(provider="anthropic", model="claude-opus-5-6"))

print(llm.complete("Name a city in Norway.").text)

for event in llm.stream("Tell me about Oslo."):
    print(event.text, end="")


class City(BaseModel):
    name: str
    population: int


print(llm.complete("Describe Oslo.", output_schema=City).output)
```

`acomplete()` and `astream()` are the async versions. To switch vendors, change the
config; the rest of the code stays the same.

- **Local models:** use `provider="openai"` with the server's `base_url`.
- **Credentials:** OpenAI's key is read from `OPENAI_API_KEY`, and Gemini's from `GOOGLE_API_KEY` or
  `GEMINI_API_KEY`. Bedrock uses your usual AWS credentials and region. For a key in another
  variable, set `api_key_env` to its name.
- **Telemetry:** pass `observability` and `metrics` to `get_llm_provider()` to record the
  duration, tokens, cost and errors of every call. Prompts and replies are left out unless
  you set `record_content=True`. Cost needs `pricing` in the config.
- **A spending limit:** `SpendingLimit(1.00).watch(llm)` gives you the same model, but it raises
  `CostLimitError` instead of answering once 1.00 is spent. Several models and agents can share one
  limit. It needs `pricing`, and can go over by the last reply.
- **Vendor features:** put them in `request_options`. For example, `{"output_config": {"effort": "high"}}`
  makes Claude think harder, and `{"temperature": 0.2}` makes many other models vary their answers
  less. Newer Claude models refuse `temperature`.
- **Fallback:** `provider="fallback"` tries several providers in order. It moves on only for
  temporary failures, so a bad API key is still reported.
- **Tests:** `provider="mock"` needs no network, and `MockLLMProvider(replies=[...])`
  follows a script.

## Local models

With [Ollama](https://ollama.com) and `ollama pull qwen3:1.7b`, no API key is needed and nothing
leaves your computer:

```python
llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
```

- **Give Ollama more room.** On most computers it reads only about 4,000 tokens by default. If a
  conversation is longer, it drops the start **without an error**, and the model answers as if it
  had never seen it. Raise the context length in the app's settings, or start the server with
  `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. More room needs more memory.
- **Then keep chats within it,** with [`context`](conversations.md#long-conversations) and a `max_tokens` well
  below that number, as replies need room too.
- **Thinking can be slow.** Models that think, such as this one, are quicker with
  `request_options={"reasoning_effort": "none"}`. If you leave it on, a low `max_tokens` can be
  used up by thinking, and the reply is then empty.

Examples: [`chat.py`](../examples/chat.py) and [`fallback.py`](../examples/fallback.py).

[All pages](README.md)
