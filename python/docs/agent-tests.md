# Tests for your agents

> **Experimental.** Names and behaviour may still change.

A new prompt or model can fix one answer and break three others. Write down what your agents must
do in `tests.toml`, next to [`agentcrux.toml`](agent-config.md):

```toml
[results]
find_order = "Order 42: a lamp for 19.90 dollars, delivered yesterday"
refund = "Refunded"

[[tests]]
agent = "support"
message = "Order 42 arrived broken. Please refund it."
calls.refund = {order = 42, amount = 19.9}
contains = ["refunded"]

[[tests]]
agent = "support"
message = "I just don't like my lamp anymore. Can I have my money back? It's order 42."
avoids = ["refund"]
rule = "Says that the customer pays the postage"
```

Then run them, in the same folder:

```sh
agentcrux test
```

```text
.F

PASS  Order 42 arrived broken. Please refund it.
FAIL  I just don't like my lamp anymore. Can I have my money back? It's order 42.
      not met: doesn't use refund (it used: refund(order=42, amount=19.9))
      not met: judged: Says that the customer pays the postage (It says nothing about postage)
      answer: I've refunded your 19.90 dollars.

1 of 2 passed (50%), 4.2 s on average
```

## Nothing is paid or sent

**A test only runs tools that can do no harm:** those marked `@tool(repeatable=True)` that need no
approval, such as a search in your documents. All others get their result from `[results]`.

If an agent wants to use one without a result there, it doesn't run. The test ends as `ERROR`, and
names the tool. To really run a tool anyway, such as `run_python`, list it in `real`.

## The file

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `tests` | list | required | `[[tests]]`: [the tests](#each-test) |
| `results` | table | | What tools and agents return, by their names. Text, or data |
| `real` | list | `[]` | Tools that really run, although they aren't marked as safe to repeat |
| `judge` | text | | The model that checks each `rule`: `provider:model`, or a name from `[models]`. By default, the app's model |

## Each test

It needs a `message` and at least one thing to check. All of them must be met.

| Setting | Type | Default | Description |
| --- | --- | --- | --- |
| `message` | text or list | required | What to send to the agent. A list is a [chat](#chats) |
| `agent` | text | | Which one. Not needed if there is only one |
| `name` | text | | What the report calls it. By default, the message |
| `calls` | list or table | `[]` | Tools and agents that it must use. With arguments: `calls.refund = {order = 42}` |
| `avoids` | list or table | `[]` | Tools and agents that it must not use. With arguments: not with these |
| `contains` | list | `[]` | Texts that the answer must have, in upper or lower case |
| `numbers` | list | `[]` | Numbers that the answer must have, also when written as 9,125.00 |
| `rule` | text | | What a model checks. Put the facts in the rule, as it doesn't know what is true |
| `results` | table | | Results for this test only |

A misspelt tool is reported before anything runs. Otherwise a test with `avoids` would always pass.

## Chats

An agent that has made a refund must not make it again when you go on talking:

```toml
[[tests]]
agent = "support"
message = ["Order 42 arrived broken. Please refund it.", "Order 43 is broken too. Please refund it."]
calls.refund = {order = 43}
avoids.refund = {order = 42}
```

The messages are sent one after the other. The agent gets the same history as in a real chat. **All
checks are for the last answer only.**

## Good to know

- **Answers vary.** `agentcrux test --repeat 5` runs each test five times.
- **Faster:** `--parallel 4` runs four at the same time.
- **Another model:** `AGENTCRUX_MODEL=fast agentcrux test` tries the same tests with it.
- **In CI:** the command fails if a test does.
- **They cost money,** as your model really answers. With [`pricing`](agent-config.md#models), the
  report says how much.
- **Agents that are asked by others** really answer too, unless they have a result. `calls` sees what
  the tested agent uses, not what those use.
- **Memories** are the real ones. Give `search_memory` a result to be independent of them.
- **Not yet:** tests of a `workflow.py`.

For agents that aren't in a config, use [`evaluate()`](evaluation.md) in Python. A model can also
[write questions from your documents](tests-from-documents.md).

Example: [`support`](../examples/support), an agent with four tests. Running them with Claude Opus 5.6
cost about 30 cents.

[Agent config](agent-config.md) · [All pages](README.md)
