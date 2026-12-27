# Security policy

## Reporting a problem

Please report it privately, not in an issue or a pull request:
[**report a vulnerability**](https://github.com/ashlabx/agentcrux/security/advisories/new).

Say what an attacker could do, how to reproduce it, and which version you used. Remove real keys and
private data. We'll reply there, and credit you in the published advisory unless you'd rather not be
named.

## Supported versions

Fixes go into the latest release only. To get them, run `pip install --upgrade agentcrux`.

## What counts

Problems we want to hear about include:

- a tool that needs approval running without it, or after a hook blocked it
- keys, prompts or replies ending up in telemetry when they shouldn't
- headers or data sent to an address that wasn't allowed
- code run by the `code_execution` layer reaching files, variables or a network it shouldn't
- a document, a reply from a server or a saved file that makes agentcrux run code or read files it
  shouldn't

## What to know when you use agentcrux

These are known limits rather than vulnerabilities:

- **Models can be misled.** Text that a model reads, such as a web page, a document or another
  agent's answer, can contain instructions, and the model may follow them. Use `needs_approval=True`
  for tools that can do harm.
- **Tools run with your access.** They can do whatever your program can, and so can an MCP server
  started with `command`.
- **Containers aren't perfect.** The `code_execution` layer relies on Docker to keep code apart, and is no
  stronger than the Docker you have installed.
- **Saved files aren't encrypted.** Chats, memories and the text of your documents are kept in SQLite
  files. New ones can be read only by your user, on systems with Unix permissions.
- **What you send to a vendor goes to that vendor.** That includes what a search finds in your
  documents and memories.
