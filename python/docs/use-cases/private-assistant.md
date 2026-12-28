# Can I ask questions about my files without sending them anywhere?

Yes. The model, the search and the saved chat can all be on your own computer, with no account or API
key. The price is speed: a small model on a laptop needs half a minute for an answer.

## Try it

You need Python 3.11 or later and [Ollama](https://ollama.com).

```sh
pip install "agentcrux[openai]"   # Ollama speaks OpenAI's API
ollama pull qwen3:1.7b
```

On a Mac, or if `pip` refuses, [install it with uv](../../README.md#start-here).

Then follow [Build your first assistant](../first-assistant.md). It takes about ten minutes, and the
finished files are in [`examples/shop_assistant`](../../examples/shop_assistant). To use your own
files, put them in its `docs` folder.

## A real run

The lamp shop assistant, on a laptop with `qwen3:1.7b`:

```text
$ python assistant.py "Can I return a lamp I used once?"
Based on the documents, you can return an unused lamp within 30 days and get a refund. However, used
lamps cannot be returned. Since the lamp was used once, it is not eligible for a return. The documents
specify that used lamps are excluded from returns.

$ python assistant.py "And if I hadn't used it?"
You can return an unused lamp within 30 days and get a refund. The documents clarify that unused lamps
are eligible for returns, while used lamps cannot be returned. Since the lamp was not used, it
qualifies for a return.

$ python assistant.py "Do you deliver to Sweden?"
The shop does not deliver to Sweden or any other countries outside of Norway. Delivery in Norway takes
2-4 days and is free for orders over 1,000 kr. However, delivery to other countries is not offered.
```

All three are right. The second only makes sense because it remembers the first, and the files never
mention Sweden.

## What it cost

Nothing but time: 22 to 27 seconds for each answer.

## Where it falls short

- **Small models make mistakes,** and even make up quotes, as [this test](test-your-agent.md) shows. Test
  yours before you rely on it.
- **It's private only while everything is local.** If you change the `llm = ...` line to a vendor's
  model, what a search finds is sent to that vendor.
- **The copies aren't encrypted.** `knowledge.db` has the text of your files, and `conversations.db` your
  chats. Anybody who can read those files can read them.
- **Long chats** can outgrow what Ollama reads. See [local models](../models.md#local-models).

**More:** [kinds of files it can read](../documents.md), and [memory](../memory.md).

[All use cases](README.md)
