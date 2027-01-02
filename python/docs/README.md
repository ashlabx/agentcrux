# agentcrux guide

New here? [Run your first agent](../README.md#start-here), then build an assistant.

**Start**

- [Build your first assistant](first-assistant.md): from your own files, with a test, in about ten minutes
- [Use cases](use-cases/README.md): what you can do with it, each with a real run

**Basics**

- [Models](models.md): Claude, OpenAI, Gemini, Bedrock and local ones
- [Tools](tools.md): let a model call your functions and MCP servers, and approve the risky ones or lock them in
- [Seeing what it does](telemetry.md): logs, timings, tokens and cost

**What it knows**

- [Your documents](documents.md): answers from your files
- [Conversations](conversations.md): chats that can be continued, and don't grow too long
- [Memory](memory.md): facts kept from one chat to the next
- [Embeddings](embeddings.md): comparing texts by meaning

**Going further**

- [Evaluation](evaluation.md): test how well an agent answers
- [Tests from your documents](tests-from-documents.md): questions that a model writes and you approve
- [Teams](teams.md): agents that help each other, also on other computers
- [Programs from a config](apps.md): describe your agents in a file, and chat with them in the terminal
  (experimental)
- [Agent config](agent-config.md): every setting of `agentcrux.toml`, with its default (experimental)
- [Tests for your agents](agent-tests.md): what each agent must do, in a file next to its config (experimental)
- [Workflows](workflows.md): several steps that survive a crash, with agents among them (experimental)
- [Code execution](code-execution.md): let a model run Python in a Docker sandbox
- [How it is built](design.md): all layers and providers, and your own code before and after each call

All [examples](../examples) are short programs to run and change.
