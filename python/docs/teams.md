# Agents that help each other

`agent_tool()` makes an agent that another agent can use as a tool:

```python
from agentcrux import agent_tool

researcher = agent_tool(
    "researcher",
    "Finds facts. Give it one clear question.",
    llm=llm,
    tools=[search_web],
    system="Answer in a few sentences, and name your sources.",
)
writer = agent_tool("writer", "Writes and edits text.", llm=llm)

run = run_tools(llm, "Write a short report on Oslo", [researcher, writer], approve=approve)
print(run.text, run.cost)  # the cost of all agents together
```

- **What it sees:** only the task it is given, not the conversation, and it starts afresh each
  time. The main agent gets only its final answer.
- **At the same time:** agents asked for together work in parallel.
- **Settings:** it takes the same options as `run_tools()`. `approve`, the hooks, telemetry and
  `record_content` come from the main agent unless you give it its own.
- **Approval:** questions reach you one at a time, and `call.agent` says which agent is asking. Use
  `needs_approval=True` to be asked before an agent gets a task at all.
- **Limits:** `max_rounds` and `timeout` apply inside each agent. An agent as a whole has no time
  limit, so that it can wait for your approval.
- **Failures:** if an agent fails, the main one is told and carries on. An error in a hook, or a
  missing `approve`, ends the whole run.
- **Telemetry:** logs and metrics have an `agent` field for calls made by an agent tool, such as
  `writer/researcher` for one used by another. `stream_tools()` shows only the main agent's steps.

Every agent makes its own model calls, so a team costs more than one agent. Start with one, and
split the work when it has too many tools or its tasks don't depend on each other.

## Agents on other computers

A2A is an [open protocol](https://a2a-protocol.org) that lets agents work together even if they were
built by different teams, with different tools:

```python
from agentcrux.tools.a2a_provider import A2AToolProvider  # pip install "agentcrux[a2a]"

travel = A2AToolProvider(
    "https://agents.example.com/travel",
    headers={"Authorization": f"Bearer {token}"},
)
run = run_tools(llm, "Plan a trip to Oslo", [travel, get_weather], approve=approve)
```

The agent becomes one tool, named and described as the agent describes itself.

- **Approval:** each task needs it, as what you send leaves your computer. Use `trusted=True` for
  an agent that may be given tasks freely.
- **Trust:** the agent's description and answers are written by others and read by your model. They
  can be wrong, or try to give it instructions.
- **Signing in:** get a key or token from whoever runs the agent, and pass it in `headers`. It is
  sent only to the address you gave, and redirects aren't followed. If the agent wants its tasks sent
  elsewhere, you get an error that names the address, and can add it to `also_allow`.
- **Questions:** if the agent asks something back, your model can answer it, and the task goes on.
- **Long tasks:** the agent is asked how it is going until it is done. After 10 minutes, set with
  `timeout`, it is told to stop.
- **Interruptions:** short ones are waited out. A task is never sent twice, as the agent may have
  acted on it already.
- **Text only:** files in an answer are mentioned to the model, but not shown.
- **Not supported:** gRPC, and letting others call your agents.

Examples: [`team.py`](../examples/team.py) and [`remote_agent.py`](../examples/remote_agent.py).

[All pages](README.md)
