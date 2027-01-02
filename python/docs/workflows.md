# Workflows

> **Experimental.** Names and behaviour may still change.

For work with several steps, of which an agent is only one: check the stock, let an agent handle
the refund, then tell the customer. [DBOS](https://github.com/dbos-inc/dbos-transact-py) runs the steps, and goes
on after a crash. agentcrux adds agents to that, and makes sure that nothing risky is quietly done
twice.

```sh
pip install "agentcrux[dbos]"
```

```python
from dbos import DBOS

from agentcrux import get_conversation_provider
from agentcrux.workflows import agent_step, run_once

DBOS(config={"name": "refunds", "system_database_url": "sqlite:///workflows.db"})
chats = get_conversation_provider()


@run_once
def tell_customer(text):
    send_email(text)


@DBOS.workflow()
def handle_return(order):
    run = agent_step(llm, f"Refund order {order}", [find_payment, refund], chats=chats)
    tell_customer(run.text)


DBOS.launch()
DBOS.start_workflow(handle_return, 42).get_result()
```

A workflow is plain Python, so use `if`, loops and functions as usual. For steps at the same time,
start other workflows with `DBOS.start_workflow()`, and call `get_result()` on each. No server is
needed: DBOS keeps its records in a file.

To skip the setup, [describe your agents in a file](apps.md).

## Which kind of step

After a crash, DBOS runs the step that hadn't finished once more, from its start. So choose by what
happens if it runs twice:

| The step | Use | After a crash in the middle |
| --- | --- | --- |
| Only looks something up, or can be repeated | `@DBOS.step()` | It runs again |
| Sends, pays or deletes something | `@run_once` | The workflow waits, and you say what happened |
| Is an agent | `agent_step()` | The agent goes on where it was. For tools that aren't `repeatable`, it waits too |

`agent_step()` takes the same arguments as [`run_tools()`](tools.md), except `save` and
`decisions`, as it does that itself.

## Answering

A workflow also waits when an agent wants a tool that [needs approval](tools.md#approving-calls).
Either way, this shows what is waiting, and answers it:

```python
from agentcrux import RUN_AGAIN, Respond
from agentcrux.workflows import answer, open_questions

for question in open_questions():
    print(question.workflow_id, question.asker, question.call)
    if question.call.interrupted:
        answer(question, Respond("The refund went through"))  # or RUN_AGAIN
    else:
        answer(question, True)
```

In a program with [`max_cost`](agent-config.md#spending), a question can also be about money. Then
`question.limit` is set, and `True` goes on for as much again.

The answers are the same as for [`run_tools()`](tools.md#approving-later). A workflow waits as long
as it takes, even if you restart the program.

To answer from another program, such as a web page, pass
`client=DBOSClient(system_database_url=...)` to both functions.

## Starting from another program

`serve(handle_return)` keeps a program running, and lets others start the workflow, such as a web
page. Call it after `DBOS.launch()`. The workflow gets the message as its first argument, and the
earlier messages as `history`, if it has such a parameter. The other program does this:

```python
from agentcrux.workflows import OFFER, DBOSClient

client = DBOSClient(system_database_url="sqlite:///workflows.db")
run = client.enqueue({"queue_name": OFFER, "workflow_name": "handle_return"}, "42")
print(run.get_result())
```

For a chat, send what came before with each message, if the workflow has a `history` parameter:

```python
from agentcrux.workflows import chat_messages

history = chat_messages(run.workflow_id, client=client)
run = client.enqueue({"queue_name": OFFER, "workflow_name": "handle_return"}, "And 43?", history)
history += chat_messages(run.workflow_id, client=client)  # once it has finished
```

**Don't send only the texts.** `chat_messages()` adds a record of what was really done, such as
`refund(order=42): "Refunded"`. Without it, an agent may think that nothing was, and do it again.
The record is also there if a run failed or isn't finished.

## Showing what it does

With `stream=True`, others can follow an agent while it works:

```python
from agentcrux.workflows import run_events

run = DBOS.start_workflow(handle_return, 42)  # with agent_step(..., stream=True) in it
for event in run_events(run.workflow_id):
    if event.type == "text":
        print(event.text, end="", flush=True)
    elif event.type == "tool_start":
        print(f"[{event.call.name}]")
```

| `event.type` | Meaning |
| --- | --- |
| `text` | The model wrote some more `event.text` |
| `discard` | A crash or a lost connection cut its reply off, and it is written again. Remove `event.text` from the end of what you show |
| `tool_start`, `tool_end` | `event.call` is about to run, or has a result, in `event.result` |

- **It waits** for the next event, and ends when the run does. Then get the result as usual.
- **It always begins at the start of the run,** also if you ask later or a second time.
- **From another program,** pass `client=DBOSClient(...)`. In async code, use `arun_events()`.
- **Agents from a [config](apps.md)** always do this. `agentcrux run` shows it in the terminal.
- **One run at a time:** an agent that got a task from another one has a run of its own, and shows up
  as a tool in the first one. Questions aren't among the events: use `open_questions()`.
- **Answers as data** have no `text` events, only tools.
- **It is saved** in the same file as the workflow, with what tools were given and the first 2,000
  characters of what they returned.

**In a web page:** [`web_chat`](../examples/web_chat) sends the events to a browser as server-sent
events (SSE), in about 100 lines.

## Good to know

- **Call `agent_step()` from the workflow itself**, not from inside a step.
- **Steps must come in the same order each time**, as DBOS finds them by their place. Read the
  clock, random numbers or files in a step, not in the workflow.
- **A program doesn't end while a workflow waits.** To stop it, press Ctrl-C twice. The workflow goes
  on waiting the next time you start the program.
- **After you change the code**, DBOS doesn't go on with workflows that the old code began. Finish
  them first, or see its documentation on versions.
- **`chats` must save to disk**, as the default does. Otherwise the workflow stops with an error
  after a crash, as nobody knows what the agent did.
- **When the model can't be reached**, the agent tries again three times before the workflow fails.
- **`run_once` steps that raise an error** aren't repeated. The error reaches the workflow.
- **`run.cost`** leaves out what was spent before a crash.
- **Not yet:** `async` workflows.

Example: [`refund_workflow.py`](../examples/refund_workflow.py), which you can crash yourself. It
works offline. [Programs from a config](apps.md) has more.

[All pages](README.md)
