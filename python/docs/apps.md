# Programs from a config

> **Experimental.** Names and behaviour may still change.

Describe your agents in `agentcrux.toml`, write what they can do as functions in `tools.py`, and
chat with them in the terminal. Runs survive a crash, and risky tools wait for you.

```sh
pip install "agentcrux[anthropic,dbos,otel]"
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

This is for Claude. For another model, see [Models](models.md) for its extra and its key.

## One agent

`agentcrux.toml`:

```toml
name = "expenses"
model = "anthropic:claude-opus-5-6"

[agents.expense_agent]
about = "Send an expense, such as: Taxi from the airport, 48 dollars."
instructions = """
You handle expenses. Read the policy first. If the expense is within it, call pay_back.
If the category or the amount is missing, ask for it.
"""
tools = ["read_policy", "pay_back"]
approval = ["pay_back"]
```

`tools.py`:

```python
def read_policy(category: str) -> str:
    """Look up the rule for a category: taxi, meal or hotel."""
    return {"taxi": "Up to 60 dollars."}.get(category, "No rule. Do not pay this.")


def pay_back(amount: float, reason: str) -> str:
    """Pay the money back to the employee."""
    return "Paid"
```

Start it with `agentcrux run` in that folder:

```text
expense_agent: Send an expense, such as: Taxi from the airport, 48 dollars.
Press Ctrl-C to stop.

You: Taxi from the airport, 48 dollars

expense_agent wants to run pay_back:
  amount: 48.0
  reason: "Taxi from the airport"
Run it? [y]es, [n]o, [l]ater: y

expense_agent: Your taxi for 48 dollars is within the limit, and has been paid back.
```

If the program stops halfway, start it again. It goes on where it was. If a tool may have run
already, it asks you what happened, unless the tool is marked `@tool(repeatable=True)`.

## Several steps and agents

Add a `workflow.py`. It is normal Python, so use `if` and loops as usual:

```python
from agentcrux.app import App, run_once

app = App.from_config()


@run_once(needs_approval=True)
def publish(text): ...


@app.workflow
def handle_incident(report):
    """Report an outage, such as: Customers can't pay."""
    findings = app.together(app.agents.log_analyst, app.agents.metrics_analyst, task=report)
    text = app.agents.writer("\n".join(findings))
    publish(text)
    return text
```

| To | Use |
| --- | --- |
| Give an agent a task | `app.agents.writer(task)` |
| Get data instead of text | `app.agents.lead(task, output=Diagnosis)`, with a pydantic model |
| Ask several agents at the same time | `app.together(one, two, task=task)` |
| Give one agent several tasks at the same time | `app.each(agent, tasks)` |
| Keep a function's result | `@app.step` |
| Do something that mustn't happen twice | `@run_once` |
| Ask a person first | `@run_once(needs_approval=True)` |

Examples:

- [refund](../examples/refund): one agent between other steps. You can crash it yourself
- [complaint](../examples/complaint): six agents, one refund to approve, and a reply that is
  reviewed until it is good
- [incident](../examples/incident): ten agents find out why a shop is down, and try fixes until it
  works again

## The config

| Setting | Meaning |
| --- | --- |
| `name` | The program's name. By default, its folder's |
| `model` | For all agents: `provider:model`, or a name from `models` |
| `[models.fast]` | A model with settings, such as `pricing`, as in [Models](models.md) |
| `[agents.NAME]` | `instructions`, and if you like `about`, `model`, `tools`, `approval` and `max_rounds` |

- **Another model for a while:** set `AGENTCRUX_MODEL`, such as to `fast`. All agents then use it.
- **Keys** don't belong in this file. They come from the environment.
- **Approval** can only be added here. A tool with `needs_approval=True` in the code always waits.

## Good to know

- **After you change `workflow.py`,** unfinished runs don't go on, as their steps may differ. The
  program names them when it starts. Changes to the config don't have this effect.
- **Traces** go to an OpenTelemetry collector or viewer on this computer (OTLP over HTTP, port 4318)
  while one listens there, and are dropped otherwise. To send them elsewhere, add an
  `[observability]` section, as in [Telemetry](telemetry.md).
- **Without a terminal**, such as in the background, `agentcrux run` doesn't chat. It waits for other
  programs, which [start the workflows](workflows.md#starting-from-another-program).
- **The class behind `output`** should only have simple fields, lists and other such classes.
