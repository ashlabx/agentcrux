# Your first agent with approvals

In about ten minutes you build an agent that handles expenses. You tell it what you spent, it checks
the rules, and it asks you before it pays. You do that in the agentcrux console, a page on your own
computer that also shows every step and what it cost.

![The agent asks for approval in the chat](images/start-approval.png)

You need a terminal and [uv](https://docs.astral.sh/uv/getting-started/installation/), which also gets
the right Python for you. On a Mac: `brew install uv`.

## 1. Install

The console isn't on PyPI yet, so this installs from a copy of the repository:

```sh
git clone https://github.com/ashlabx/agentcrux
mkdir my-agents
cd my-agents
uv venv --python 3.14
source .venv/bin/activate
uv pip install "../agentcrux/python[anthropic,dbos,otel]" ../agentcrux/console
```

On Windows, the fifth line is `.venv\Scripts\activate`.

## 2. Connect a model

This guide uses Claude. A message like the one below costs about a cent. Sign in once:

```sh
ant auth login   # or set ANTHROPIC_API_KEY
```

`ant` is [Anthropic's command line tool](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart).
To use a free model on your own computer instead, see [below](#use-a-local-model).

## 3. Describe the agent

Make a folder called `expenses` in `my-agents`, with two files. This one says who the agent is, as
`expenses/agentcrux.toml`:

```toml
name = "expenses"
model = "claude"

[models.claude]
provider = "anthropic"
model = "claude-opus-5-6"
pricing = { input = 4, output = 20 }  # dollars per million tokens, to show costs

[agents.expense_agent]
about = "Send an expense, such as: Taxi from the airport, 48 dollars."
instructions = """
You handle expenses. Read the policy first. If the expense is within it, call pay_back.
Otherwise don't pay, and say why. If the category or the amount is missing, ask for it.
End with one short sentence to the employee.
"""
tools = ["read_policy", "pay_back"]
approval = ["pay_back"]
```

And this one says what it can do, as `expenses/tools.py`:

```python
def read_policy(category: str) -> str:
    """Look up the company's rule for a category: taxi, meal or hotel."""
    rules = {"taxi": "Up to 60 dollars.", "meal": "Up to 40 dollars."}
    return rules.get(category, "No rule. Do not pay this.")


def pay_back(amount: float, reason: str) -> str:
    """Pay the money back to the employee, in dollars."""
    print(f"Paid {amount} dollars: {reason}")
    return "Paid"
```

The model reads the text under each `def` to know what the function is for, so it is needed.
`approval` makes `pay_back` wait for you. Nothing here really pays: that's where your own code goes.

## 4. Start it

```sh
agentcrux run expenses
```

It says that it is ready. Leave it running, and open a second terminal in `my-agents` for the
console:

```sh
source .venv/bin/activate
agentcrux-console add expenses
agentcrux-console
```

The console opens in your browser. Next time, you only need the first and the last line.

## 5. Chat with it

Choose **Chat**, and send:

> Taxi from the airport, 48 dollars

The agent reads the policy, and then asks to run `pay_back`. Choose **Approve**. You have five
seconds to undo that. Then the first terminal says that it paid, and the agent replies in the chat.

Then try these:

- *48 dollars please*: it should ask what it was for. Answer in the same chat.
- *Dinner, 95 dollars*: that's over the limit, so it shouldn't pay.
- *Taxi, 20 dollars*, and choose **Decline**. You can say why, and the agent takes it into account.

A model decides here, so its words differ each time, and it can be wrong. That's what the approval
is for.

## 6. See what it did

Choose the link below a reply, such as `expense_agent-3fa9c1`. You see every step, how long it took,
and what it cost.

![A run with its steps and costs](images/start-run.png)

**Overview** and **Cost** add this up for all your agents.

Now try the unusual part. Send another taxi, and while it waits for you, stop the program in the first
terminal with Ctrl-C. Start it again, and approve. The agent goes on where it was, and pays once.

## 7. Make it yours

Give the agent another tool. Add this to `tools.py`:

```python
def to_dollars(amount: float, currency: str) -> str:
    """Convert an amount to dollars, from EUR, GBP or NOK."""
    rates = {"EUR": 1.10, "GBP": 1.30, "NOK": 0.10}
    if currency not in rates:
        return "Unknown currency"
    return f"{amount * rates[currency]:.2f} dollars"
```

Name it in `agentcrux.toml`:

```toml
tools = ["read_policy", "to_dollars", "pay_back"]
```

Restart the program, and send *Taxi in Oslo, 400 kroner*.

For another agent, copy the folder, and change its `name`, instructions and tools. Run it in a
terminal of its own, and add it to the console in the same way.

**What next**

- [Programs from a config](apps.md): several agents, steps in Python, and all settings
- [The incident example](../examples/incident): ten agents that repair a shop
- [The console](../../console/README.md): what each page shows

## Use a local model

Install [Ollama](https://ollama.com), and then:

```sh
ollama pull qwen3:1.7b
uv pip install "../agentcrux/python[openai]"
```

Add this to `agentcrux.toml`, and set `model = "local"` at the top:

```toml
[models.local]
provider = "openai"  # Ollama speaks OpenAI's API
model = "qwen3:1.7b"
base_url = "http://localhost:11434/v1"
```

A model this small shows how everything works, but often misjudges an expense. Larger ones do better.

## If something goes wrong

| You see | Do this |
| --- | --- |
| `command not found: agentcrux` | Run `source .venv/bin/activate` in `my-agents`. Each new terminal needs it |
| *there is no agentcrux.toml* | Run it from `my-agents`, or check the file's name and folder |
| *there is no function ... in tools.py* | The names under `tools` must be those of functions in `tools.py` |
| *Waiting for the program* in the chat | The program isn't running. Start it as in step 4 |
| An error about a key or signing in | Repeat step 2, then restart the program |
| No costs | The program must run while the console does, and its model needs `pricing` |
