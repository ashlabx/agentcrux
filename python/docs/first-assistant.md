# Build your first assistant

In about ten minutes you'll have an assistant that answers questions from your own files, remembers
the chat, and comes with a test that shows how well it answers.

You need `agentcrux[openai]`, and [Ollama](https://ollama.com) running with `qwen3:1.7b`. If `pip`
refuses, [install it with uv](../README.md#start-here). To use Claude or another model, change the `llm = ...` line as shown
[there](../README.md#other-models).

## 1. Give it something to know

Make a folder with a folder `docs` in it, and two files in that. `docs/returns.md`:

```markdown
# Returns

You can return unused lamps within 30 days and get your money back. Used lamps can't be returned.

Refunds reach your account within 5 working days.
```

And `docs/delivery.md`:

```markdown
# Delivery

Delivery in Norway takes 2 to 4 days and costs 79 kr. It is free for orders over 1,000 kr.

We don't deliver to other countries.
```

Your own files work too: Word, web pages, text and [more](documents.md).

## 2. Write the assistant

Save this next to `docs`, as `assistant.py`:

```python
"""Answers questions from the files in docs, and remembers the chat."""

import sys
from pathlib import Path

from agentcrux import (
    ConversationsLayerConfig,
    KnowledgeLayerConfig,
    LLMLayerConfig,
    Message,
    get_conversation_provider,
    get_knowledge_provider,
    get_llm_provider,
    knowledge_tools,
    run_tools,
)

FOLDER = Path(__file__).parent
SYSTEM = """You help the customers of a lamp shop. Search the documents before you answer a
question about the shop. If they don't have the answer, say that you don't know."""

llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
knowledge = get_knowledge_provider(KnowledgeLayerConfig(path=FOLDER / "knowledge.db"))
knowledge.add_folder(FOLDER / "docs")


def ask(messages):
    return run_tools(llm, messages, knowledge_tools(knowledge), system=SYSTEM)


if __name__ == "__main__":
    chats = get_conversation_provider(ConversationsLayerConfig(path=FOLDER / "conversations.db"))
    chat = chats.load("my chat")
    question = " ".join(sys.argv[1:]) or input("You: ")
    run = ask([*chat.messages, Message.user(question)])
    chats.save(chat, run.messages)
    print(run.text)
```

- `add_folder()` reads the files into `knowledge.db`. The next time, it only reads what changed.
- `knowledge_tools()` gives the model a tool to search them.
- `chats.load()` and `chats.save()` keep the chat in `conversations.db`.

## 3. Ask it something

```sh
python assistant.py "Can I return a lamp I used once?"
python assistant.py "And if I hadn't used it?"
```

It should say no, and then yes, within 30 days. The second question only makes sense because it
remembers the first. A small local model can take up to a minute to answer; Claude takes a few seconds.
It can also be less clear, such as "Yes, if it's unused" for the first question.

To start a new chat, delete `conversations.db`.

## 4. Test it

One good answer doesn't show that the next one will be good. Save this as `check.py`:

```python
"""Tests how well the assistant answers."""

from assistant import ask

from agentcrux import Case, evaluate
from agentcrux.evaluation import contains_number, used_tool

cases = [
    Case(
        "How many days do I have to return a lamp?",
        [contains_number(30), used_tool("search_documents")],
    ),
    Case("What does delivery cost for an order of 500 kr?", [contains_number(79)]),
    Case("How soon do I get my money back?", [contains_number(5)]),
]
print(evaluate(ask, cases))
```

`python check.py` asks all three questions. With a local model that takes about two minutes. It prints
something like this:

```text
PASS  How many days do I have to return a lamp?
PASS  What does delivery cost for an order of 500 kr?
PASS  How soon do I get my money back?

3 of 3 passed (100%), 39.4 s on average
```

Run it again whenever you change the instructions, the files or the model. Small models get things
wrong now and then, so one that fails here may not be your mistake.

## What next

- [Give it more tools](tools.md), such as looking up an order, with your approval for risky ones
- [See what it does](telemetry.md): each step, how long it took and what it cost
- [Let it remember facts](memory.md) from one chat to the next
- [Test more](evaluation.md), and compare models
- [Have test questions written](tests-from-documents.md) from your own files

The finished files are in [`examples/shop_assistant`](../examples/shop_assistant).
