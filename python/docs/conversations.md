# Conversations

## Saving conversations

```python
from agentcrux import Message, get_conversation_provider

chats = get_conversation_provider()  # a SQLite file, conversations.db in the current folder

chat = chats.load("trip")  # empty the first time
run = run_tools(llm, [*chat.messages, Message.user("And on Sunday?")], [get_weather])
chats.save(chat, run.messages)
```

- **Another file:** `ConversationsLayerConfig(path="~/chats.db")`.
- **Two programs at once:** if someone else saved the chat after you loaded it, `save()` raises
  `ConversationConflictError` and changes nothing. Load it again and retry.
- **Going on after a crash:** pass `save=lambda messages: chats.save(chat, messages)` to
  `run_tools()`. See [Surviving a crash](tools.md#surviving-a-crash).
- **Waiting for approval:** `chat.pending` lists the tool calls that someone still has to approve.
  See [Approving later](tools.md#approving-later).
- **Finding and deleting:** `recent()` lists the latest chats, and `delete(id)` removes one.
- **Async:** `aload()`, `asave()`, `arecent()` and `adelete()`.
- **Privacy:** the file holds everything in the chat, tool results included, and isn't
  encrypted. Keep it out of version control.
- **Users:** any text can be an id, and nothing checks who asks for it. If your app has users,
  make sure they can only name their own chats.

Example: [`saved_chat.py`](../examples/saved_chat.py).

## Long conversations

A chat that keeps growing costs more with every message, and in the end no longer fits the
model. Set a size, and the oldest part is left out once it gets there:

```python
from agentcrux import ContextLayerConfig

run = run_tools(llm, messages, tools, context=ContextLayerConfig(max_tokens=100_000))
```

| `provider` | What happens to the oldest messages | |
| --- | --- | --- |
| `drop` (default) | They are left out | Free, but the model forgets them |
| `summarize` | A model replaces them with a summary | An extra call each time, and details can be lost or wrong |

- **Off by default:** without `context`, everything is sent.
- **Nothing is deleted:** `run.messages` still has every message, with a mark where the chat was
  cut. Save them and continue as usual, and the model keeps getting the shorter version.
- **How much is kept:** half of `max_tokens`, or `keep_tokens` if you set it. Trimming rarely
  but deeply keeps a vendor's prompt cache useful.
- **What is kept:** the newest whole turns. In a turn that is too long by itself, the question
  and the latest tool calls with their results.
- **Sizes are estimates,** and too low for base64 text. Stay well below the model's own limit,
  with room for the reply. One message that is too long by itself is still sent.
- **A cheaper model for summaries:** set `llm=LLMLayerConfig(...)` in the config. It is sent the
  older messages, so choose one you trust with them. Their cost is included in `run.cost`
  if that config has `pricing`.
- **Failed summaries** raise an error, like any failed model call.
- **Telemetry:** a `context.trim` span, and a `context.too_large` warning if a request couldn't
  be made small enough.
- **Without `run_tools()`:** `get_context_provider(config, llm=llm).trim(messages).messages`
  gives the messages to pass to the model, and `atrim()` is the async version.

Example: [`long_chat.py`](../examples/long_chat.py).

[All pages](README.md)
