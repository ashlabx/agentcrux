# Comparing texts by meaning

An embedding model turns a text into a vector, a list of numbers. Texts with a similar meaning
get similar vectors, even if they share no words.

```python
from agentcrux import EmbeddingLayerConfig, get_embedding_provider, similarity

embedding = get_embedding_provider(
    EmbeddingLayerConfig(provider="openai", model="text-embedding-3-small")
)

texts = ["Sam prefers metric units", "The deploy failed"]
stored = embedding.embed(texts)
[wanted] = embedding.embed(["metres or feet?"], query=True).vectors

print(max(zip(stored.vectors, texts), key=lambda pair: similarity(wanted, pair[0]))[1])
```

- **`query=True`** marks what somebody is searching for. Many models treat it differently from
  the texts to be found.
- **Local models:** use `provider="openai"` with the server's `base_url`, as for chat. Many need
  a `query_prefix` and `text_prefix`; the model's documentation says which.
- **Don't mix models:** vectors from different models, or with different `dimensions`, can't be
  compared. If you switch, embed everything again.
- **Long lists** are split into as many requests as needed. **Long texts** aren't split: some
  vendors reject them, and others use only the start without saying so.
- **Bedrock:** Amazon Titan and Cohere models.
- **Telemetry and cost** work as for chat, with `price` in the config. Texts are never recorded.
- **Async:** `aembed()`.

Tested for real with EmbeddingGemma in Ollama. OpenAI, Gemini and Bedrock have so far only been
tested with their SDKs against a local fake server.

Example: [`find_similar.py`](../examples/find_similar.py).

[All pages](README.md)
