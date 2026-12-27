# Remembering across conversations

```python
from agentcrux import get_memory_provider, memory_tools

memory = get_memory_provider()  # a SQLite file, memories.db in the current folder

memory.add("Sam prefers metric units")
memory.search("which units?")

# Or let the model do it
run = run_tools(llm, "How tall is Everest?", memory_tools(memory), approve=approve)
```

- **Search is by word** unless you set `embedding`, as below: "which units?" finds the memory
  above, but "metres or feet?" doesn't. English word endings are ignored.
- **Saving needs approval:** `memory_tools(memory)` lets the model search freely, but asks before
  it saves. `save="never"` only lets it search.

> **Careful with `save="always"`.** A web page or tool result can talk the model into saving
> something false, which then affects later chats.

- **Where it came from:** each memory has a `source`. It is `"model"` for those the model saved,
  and otherwise `"user"` unless you pass another.
- **Correcting:** `recent()` lists memories, and `delete(id)` removes one. The model can't delete.
- **Async:** `aadd()`, `asearch()`, `arecent()` and `adelete()`.
- **Privacy:** the file isn't encrypted. Keep it out of version control.
- **Users:** nothing separates one person's memories from another's. If your app has users, give
  each their own file.

## Suggesting what to remember

During a chat, a model can miss facts that are mentioned in passing. `suggest_memories()` reads
the chat afterwards and suggests what to keep. It saves nothing itself:

```python
from agentcrux import suggest_memories

for found in suggest_memories(llm, run.messages, memory):
    if input(f"Remember {found.text!r}? ") == "y":
        memory.add(found.text)
        if found.replaces:  # a memory that this one makes out of date
            memory.delete(found.replaces.id)
```

- **Only what the user said counts,** not tool results or the model's own words. Each suggestion
  has a `quote` from the user, and any whose quote isn't in the chat is dropped.
- **Check them before saving.** The model can still misread a quote, or take text that the user
  pasted for their own words.
- **Use a capable model.** In a small test, Claude Opus 5.6 found every fact and nothing wrong. A
  very small local model also suggested things that weren't facts about the user.
- **It costs at least one more call,** and a long chat takes several. `max_tokens` sets how much
  is read at a time.
- **Async:** `asuggest_memories()`.

Example: [`suggest_memories.py`](../examples/suggest_memories.py).

## Searching by meaning

With an [embedding model](embeddings.md), "metres or feet?" finds "Sam prefers
metric units". This one runs on your own computer, with [Ollama](https://ollama.com) and
`ollama pull embeddinggemma`:

```python
from agentcrux import EmbeddingLayerConfig, MemoryLayerConfig, get_memory_provider

embedding = EmbeddingLayerConfig(
    provider="openai",
    base_url="http://localhost:11434/v1",
    model="embeddinggemma",
    query_prefix="task: search result | query: ",
    text_prefix="title: none | text: ",
)
memory = get_memory_provider(MemoryLayerConfig(embedding=embedding))
```

- **Exact words still count a little,** which helps with names and numbers.
- **It always finds something,** even if nothing is relevant. The model is told to ignore
  memories that don't fit.
- **Existing files work.** The first search embeds every memory in the file, so it can be slow.
  Later ones embed only what's new. Changing the model starts again.
- **If the embedding model can't be reached,** the search is by word, and a warning is logged if
  you pass `observability`.
- **Privacy:** with a vendor's model, every memory and every search is sent to that vendor.

Example: [`memory.py`](../examples/memory.py).

[All pages](README.md)
