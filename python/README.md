# agentcrux (Python)

A toolkit for developing AI agents locally, with observability and
metrics built in. Status: pre-alpha.

## Quickstart

```sh
pip install agentcrux
```

An agent with one tool, that records what it does:

```python
from agentcrux import (
    MetricsLayerConfig,
    ObservabilityLayerConfig,
    ToolCall,
    get_metrics_provider,
    get_observability_provider,
    run_tools,
    tool,
)
from agentcrux.llm import MockLLMProvider

telemetry = {
    "observability": get_observability_provider(ObservabilityLayerConfig(provider="stdlib")),
    "metrics": get_metrics_provider(MetricsLayerConfig(provider="in_memory")),
}


@tool
def get_weather(city: str) -> str:
    """Get the current weather."""
    return "8 degrees and raining"


# A scripted model, so this runs without an API key.
lookup = ToolCall(id="1", name="get_weather", arguments={"city": "Oslo"})
llm = MockLLMProvider(replies=[lookup, "Yes, it's raining in Oslo."], **telemetry)

run = run_tools(llm, "Do I need an umbrella in Oslo?", [get_weather], **telemetry)
print(run.text)
print(telemetry["metrics"].snapshot()["counters"])
```

It prints the answer and the totals, and logs each step as a line of JSON. Shortened:

```text
{"event": "agent.run.start", "tool_count": 1, ...}
{"event": "llm.call.end", "stop_reason": "tool_use", "output_tokens": 1, "duration_ms": 0.2, ...}
{"event": "tool.call.end", "tool": "get_weather", "status": "ok", "duration_ms": 0.3, ...}
{"event": "llm.call.end", "stop_reason": "stop", "output_tokens": 5, "duration_ms": 0.1, ...}
{"event": "agent.run.end", "rounds": 2, "stop_reason": "stop", "duration_ms": 1.6, ...}
```

For a real model, replace `MockLLMProvider(...)` with
`get_llm_provider(LLMLayerConfig(provider="anthropic", model="claude-opus-5-6"), **telemetry)`.

**Telemetry is off until you pass it in**, and what's sent to and from the model is left out
unless you ask for it. To send it to an OpenTelemetry backend instead, use `provider="otel"` and
the `otel` extra. To record your own steps, see [`telemetry.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/telemetry.py).

## Layers

| Layer | Providers |
| --- | --- |
| `observability`: events and timed spans | `noop` (default), `stdlib`, `otel` |
| `llm`: chat, tools, streaming, structured output | `anthropic`, `openai`, `gemini`, `bedrock`, `fallback`, `mock` |
| `tools`: running functions and other agents for a model | `local`, `mcp`, `a2a`, `mock` |
| `conversations`: chats that can be continued later | `sqlite` (default), `in_memory` |
| `context`: keeping long chats within a size | `drop` (default), `summarize` |
| `memory`: facts kept across chats | `sqlite` (default), `in_memory` |
| `embedding`: comparing texts by meaning | `openai`, `gemini`, `bedrock`, `mock` |
| `code_execution`: running Python that a model wrote | `docker` (default), `mock` |
| `knowledge`: searching your own documents | `sqlite` (default), `in_memory` |
| `evaluation`: testing how well an agent answers | judges: `llm` (default), `mock` |
| `metrics`: counters, gauges, distributions | `noop` (default), `in_memory`, `stdlib`, `otel` |

Anthropic has been tried against the live service, and local models with Ollama. OpenAI, Gemini
and Bedrock have so far only been tested with their SDKs against a local fake server.

## Talking to a model

```sh
pip install 'agentcrux[anthropic]'   # or openai, gemini, bedrock
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

```python
from pydantic import BaseModel

from agentcrux import LLMLayerConfig, get_llm_provider

llm = get_llm_provider(LLMLayerConfig(provider="anthropic", model="claude-opus-5-6"))

print(llm.complete("Name a city in Norway.").text)

for event in llm.stream("Tell me about Oslo."):
    print(event.text, end="")


class City(BaseModel):
    name: str
    population: int


print(llm.complete("Describe Oslo.", output_schema=City).output)
```

`acomplete()` and `astream()` are the async versions. To switch vendors, change the
config; the rest of the code stays the same.

- **Local models:** use `provider="openai"` with the server's `base_url`; see
  [below](#local-models).
- **Telemetry:** pass `observability` and `metrics` to `get_llm_provider()` to record the
  duration, tokens, cost and errors of every call. Prompts and replies are left out unless
  you set `record_content=True`. Cost needs `pricing` in the config.
- **Vendor features:** put them in `request_options`, e.g. `{"temperature": 0.2}`.
- **Fallback:** `provider="fallback"` tries several providers in order. It moves on only for
  temporary failures, so a bad API key is still reported.
- **Tests:** `provider="mock"` needs no network, and `MockLLMProvider(replies=[...])`
  follows a script.

### Local models

With [Ollama](https://ollama.com) and `ollama pull qwen3:1.7b`, no API key is needed and nothing
leaves your computer:

```python
llm = get_llm_provider(
    LLMLayerConfig(provider="openai", model="qwen3:1.7b", base_url="http://localhost:11434/v1")
)
```

- **Give Ollama more room.** On most computers it reads only about 4,000 tokens by default. If a
  conversation is longer, it drops the start **without an error**, and the model answers as if it
  had never seen it. Raise the context length in the app's settings, or start the server with
  `OLLAMA_CONTEXT_LENGTH=16384 ollama serve`. More room needs more memory.
- **Then keep chats within it,** with [`context`](#long-conversations) and a `max_tokens` well
  below that number, as replies need room too.
- **Thinking can be slow.** Models that think, such as this one, are quicker with
  `request_options={"reasoning_effort": "none"}`. If you leave it on, a low `max_tokens` can be
  used up by thinking, and the reply is then empty.

## Giving a model tools

```python
from agentcrux import run_tools, tool


@tool
def get_weather(city: str) -> str:
    """Get the current weather.

    Args:
        city: The city's name.
    """
    return "18°C and sunny"


@tool(needs_approval=True)
def delete_file(path: str) -> str:
    """Delete a file."""
    ...


def approve(call) -> bool:
    return input(f"Run {call.name} with {call.arguments}? [y/N] ") == "y"


run = run_tools(llm, "How warm is Oslo?", [get_weather, delete_file], approve=approve)
print(run.text)
```

`run_tools()` calls the model, runs the tools it asks for, and repeats until it answers.
`arun_tools()` is the async version. Type hints become the tool's schema and are checked on
every call.

> **Mark risky tools.** The model chooses when to call a tool and with what, and text it reads
> along the way can influence it. Use `needs_approval=True` for anything that deletes, sends,
> buys or can't be undone. agentcrux can't tell which tools those are.

- **Hooks:** `before(call)` can change the arguments, or raise `ToolBlocked` to stop a call.
  `after(call, result)` can change the result. Any other exception in a hook ends the run.
- **Limits:** 10 rounds, 60 seconds per tool and 50,000 characters per result, set with
  `max_rounds`, `timeout` and `max_result_chars`. Python can't stop a running function, so one
  that times out may still finish.
- **Parallel calls:** tools asked for together run at the same time. Pass `parallel=False` if
  yours aren't thread-safe.
- **Telemetry:** pass `observability` and `metrics` here too. Arguments and results are left
  out unless you set `record_content=True`.

### Showing progress

`stream_tools()` and `astream_tools()` take the same arguments, and yield events as they happen:

```python
for event in stream_tools(llm, "How warm is Oslo?", [get_weather]):
    if event.type == "text":
        print(event.text, end="", flush=True)
    elif event.type == "tool_start":
        print(f"[running {event.call.name}]")
```

The other types are `tool_end`, with a `result`, and `done`, with the same `run` that
`run_tools()` returns. If you stop reading, no further tools are run. In async code, wrap the
stream in `contextlib.aclosing()` if you might stop early.

### Agents that help each other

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

### Agents on other computers

A2A is an [open protocol](https://a2a-protocol.org) that lets agents work together even if they were
built by different teams, with different tools:

```python
from agentcrux.tools.a2a_provider import A2AToolProvider  # pip install 'agentcrux[a2a]'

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

### Tools from MCP servers

```python
from agentcrux.tools.mcp_provider import McpToolProvider  # pip install 'agentcrux[mcp]'

with McpToolProvider(
    command=["npx", "-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    prefix="files_",
    trusted=["read_text_file", "list_directory"],
) as files:
    run = run_tools(llm, "What's in /tmp?", [files, get_weather], approve=approve)
```

For a server that is already running, use `url=` and `headers=` instead of `command=`.

- **Approval:** every tool needs it unless you name it in `trusted`. The server's own claims
  that a tool is harmless are ignored.
- **Trust the server too:** one started with `command` is a program with your user's access to
  this computer, and approval only covers what the model asks it to do. The names, descriptions
  and results a server sends are also read by the model.
- **Fewer tools:** `only=[...]` offers just those. Each tool's description is sent to the model
  on every round, which costs tokens.
- **Environment:** the program doesn't see your environment variables, apart from a few like
  `PATH`. Pass what it needs with `env={...}`.
- **Text only:** images and other files in results are mentioned to the model, but not shown.

Examples: [`quickstart.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/quickstart.py), [`mcp_tools.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/mcp_tools.py), [`chat.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/chat.py), [`tool_use.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/tool_use.py),
[`team.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/team.py),
[`remote_agent.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/remote_agent.py),
[`fallback.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/fallback.py).

## Code execution

Models are poor at arithmetic but good at writing programs. This lets one run Python in a
[Docker](https://docs.docker.com/get-docker/) container, to calculate things or analyze data:

```python
from agentcrux import code_tools, get_code_execution_provider

code = get_code_execution_provider()  # Docker must be running; the first use downloads an image
tools = code_tools(code, files=["sales.csv"], save_to="results")
run = run_tools(llm, "Which month was best? Draw a chart.", tools)
```

Each run gets a new container, which is removed afterwards.

| | By default | To change it |
| --- | --- | --- |
| Internet | none | `network=True` |
| Your files | none; copies of those in `files` | `files=[...]` |
| Your environment variables | none | |
| Time | 30 seconds | `timeout` |
| Memory, with files | 512 MB, 256 MB of it for files | `memory_mb`, `disk_mb` |
| Processors | 1 | `cpus` |

Set these in `CodeExecutionLayerConfig`, apart from `files`.

- **Results:** the model sees what the code prints. Files the code makes are thrown away unless you
  set `save_to`. Files that were in that folder before are never replaced.
- **Packages:** the default image has only Python's standard library. For more, build your own
  with `docker build -t my-analysis .`, and use `CodeExecutionLayerConfig(image="my-analysis")`:

  ```dockerfile
  FROM python:3.14-slim
  RUN pip install pandas matplotlib
  ```

- **Approval:** isn't needed by default, as the code can't reach anything of yours. With
  `network=True` it is, because the code could then send your data away, or reach other devices on
  your network. `needs_approval` changes this.
- **How safe it is:** a container is a strong barrier, but not a perfect one, as it shares the
  kernel of the system Docker runs on. Keep Docker up to date, and don't use this to run code from
  people who mean harm.
- **Privacy:** what the code prints from your files is sent to the model.
- **Without a model:** `code.run("print(6 * 7)")` gives a `CodeResult` with `output`, `exit_code`,
  `stopped` and `files`.
- **Python only,** and there is no way to run it without Docker.

Example: [`run_code.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/run_code.py).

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
- **Finding and deleting:** `recent()` lists the latest chats, and `delete(id)` removes one.
- **Async:** `aload()`, `asave()`, `arecent()` and `adelete()`.
- **Privacy:** the file holds everything in the chat, tool results included, and isn't
  encrypted. Keep it out of version control.
- **Users:** any text can be an id, and nothing checks who asks for it. If your app has users,
  make sure they can only name their own chats.

Example: [`saved_chat.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/saved_chat.py).

## Remembering across conversations

```python
from agentcrux import get_memory_provider, memory_tools

memory = get_memory_provider()  # a SQLite file, memories.db in the current folder

memory.add("Sam prefers metric units")
memory.search("which units?")

# Or let the model do it
run = run_tools(llm, "How tall is Everest?", memory_tools(memory), approve=approve)
```

- **Search is by word** unless you set `embedding`, as below: "which units?" finds the memory
  above, but "metres or feet?" doesn't. English word endings are ignored.
- **Saving needs approval:** `memory_tools(memory)` lets the model search freely, but asks before
  it saves. `save="never"` only lets it search.

> **Careful with `save="always"`.** A web page or tool result can talk the model into saving
> something false, which then affects later chats.

- **Where it came from:** each memory has a `source`. It is `"model"` for those the model saved,
  and otherwise `"user"` unless you pass another.
- **Correcting:** `recent()` lists memories, and `delete(id)` removes one. The model can't delete.
- **Async:** `aadd()`, `asearch()`, `arecent()` and `adelete()`.
- **Privacy:** the file isn't encrypted. Keep it out of version control.
- **Users:** nothing separates one person's memories from another's. If your app has users, give
  each their own file.

### Suggesting what to remember

During a chat, a model can miss facts that are mentioned in passing. `suggest_memories()` reads
the chat afterwards and suggests what to keep. It saves nothing itself:

```python
from agentcrux import suggest_memories

for found in suggest_memories(llm, run.messages, memory):
    if input(f"Remember {found.text!r}? ") == "y":
        memory.add(found.text)
        if found.replaces:  # a memory that this one makes out of date
            memory.delete(found.replaces.id)
```

- **Only what the user said counts,** not tool results or the model's own words. Each suggestion
  has a `quote` from the user, and any whose quote isn't in the chat is dropped.
- **Check them before saving.** The model can still misread a quote, or take text that the user
  pasted for their own words.
- **Use a capable model.** In a small test, Claude Opus 5.6 found every fact and nothing wrong. A
  very small local model also suggested things that weren't facts about the user.
- **It costs at least one more call,** and a long chat takes several. `max_tokens` sets how much
  is read at a time.
- **Async:** `asuggest_memories()`.

Example: [`suggest_memories.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/suggest_memories.py).

### Searching by meaning

With an [embedding model](#comparing-texts-by-meaning), "metres or feet?" finds "Sam prefers
metric units". This one runs on your own computer, with [Ollama](https://ollama.com) and
`ollama pull embeddinggemma`:

```python
from agentcrux import EmbeddingLayerConfig, MemoryLayerConfig, get_memory_provider

embedding = EmbeddingLayerConfig(
    provider="openai",
    base_url="http://localhost:11434/v1",
    model="embeddinggemma",
    query_prefix="task: search result | query: ",
    text_prefix="title: none | text: ",
)
memory = get_memory_provider(MemoryLayerConfig(embedding=embedding))
```

- **Exact words still count a little,** which helps with names and numbers.
- **It always finds something,** even if nothing is relevant. The model is told to ignore
  memories that don't fit.
- **Existing files work.** The first search embeds every memory in the file, so it can be slow.
  Later ones embed only what's new. Changing the model starts again.
- **If the embedding model can't be reached,** the search is by word, and a warning is logged if
  you pass `observability`.
- **Privacy:** with a vendor's model, every memory and every search is sent to that vendor.

Example: [`memory.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/memory.py).

## Searching your documents

Point it at a folder, and a model can answer from your files and say where it found the answer:

```python
from agentcrux import get_knowledge_provider, knowledge_tools

knowledge = get_knowledge_provider()  # a SQLite file, knowledge.db in the current folder
result = knowledge.add_folder("docs")
print(result.skipped)  # files that couldn't be read, and why

print(run_tools(llm, "How long do refunds take?", knowledge_tools(knowledge)).text)
```

| Kind | Files | Needs |
| --- | --- | --- |
| Text | plain text, code, Markdown, HTML, CSV, JSON and other text files | |
| Office | Word (`.docx`), PowerPoint (`.pptx`), OpenDocument (`.odt`, `.odp`, `.ods`) | |
| Other | e-books (`.epub`), emails (`.eml`), notebooks (`.ipynb`) | |
| PDF, Excel, RTF | `.pdf`, `.xlsx`, `.rtf` | `pip install 'agentcrux[documents]'` |
| Scans and pictures | scanned PDF pages, `.png`, `.jpg`, `.webp`, `.gif` | a model that reads images |

- **Updating:** call `add_folder()` again. It takes in only files that changed, and drops those
  that are gone. `add_file()` adds one file, and `add_text()` a text from elsewhere.
- **Scans and pictures:** pass `llm` to `get_knowledge_provider()`. Each one costs a call, but only
  once unless the file changes. A PDF page with any text isn't treated as a scan, so text inside
  its pictures is missed.
- **Not supported:** old Office files (`.doc`, `.xls`, `.ppt`), sound, video, zip files and files
  with a password. They are listed in `skipped`. To add a kind of file, pass `readers`, such as
  `{".log": read_log}`, with a function that turns bytes into a list of `Section`.
- **By word or by meaning,** as for memory. Set `embedding` in `KnowledgeLayerConfig` to
  [search by meaning](#searching-by-meaning). Every passage is then embedded when you add it. With
  a local model on a laptop without a graphics card, a few hundred passages can take minutes.
- **Left out of folders:** hidden files, links, `node_modules`, `venv`, and files that usually hold
  keys, such as `.pem`. Other secrets in your files aren't recognized, so choose the folder with
  care: the text is copied to a file that isn't encrypted, and what a search finds is sent to the
  model.
- **Trust:** if somebody else can write to the documents, they can try to give the model
  instructions. Be careful about combining this with tools that can do harm.
- **Size:** a search by meaning looks at every passage, which takes about a third of a second for
  10,000 of them.
- **Async:** `aadd_folder()`, `asearch()` and so on.

Example: [`ask_documents.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/ask_documents.py).

## Comparing texts by meaning

An embedding model turns a text into a vector, a list of numbers. Texts with a similar meaning
get similar vectors, even if they share no words.

```python
from agentcrux import EmbeddingLayerConfig, get_embedding_provider, similarity

embedding = get_embedding_provider(
    EmbeddingLayerConfig(provider="openai", model="text-embedding-3-small")
)

texts = ["Sam prefers metric units", "The deploy failed"]
stored = embedding.embed(texts)
[wanted] = embedding.embed(["metres or feet?"], query=True).vectors

print(max(zip(stored.vectors, texts), key=lambda pair: similarity(wanted, pair[0]))[1])
```

- **`query=True`** marks what somebody is searching for. Many models treat it differently from
  the texts to be found.
- **Local models:** use `provider="openai"` with the server's `base_url`, as for chat. Many need
  a `query_prefix` and `text_prefix`; the model's documentation says which.
- **Don't mix models:** vectors from different models, or with different `dimensions`, can't be
  compared. If you switch, embed everything again.
- **Long lists** are split into as many requests as needed. **Long texts** aren't split: some
  vendors reject them, and others use only the start without saying so.
- **Bedrock:** Amazon Titan and Cohere models.
- **Telemetry and cost** work as for chat, with `price` in the config. Texts are never recorded.
- **Async:** `aembed()`.

Tested for real with EmbeddingGemma in Ollama. OpenAI, Gemini and Bedrock have so far only been
tested with their SDKs against a local fake server.

Example: [`find_similar.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/find_similar.py).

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

Example: [`long_chat.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/long_chat.py).

## Testing how well an agent answers

A change to a prompt, model or tool can fix one answer and break three others. To see that, write
down questions and what a good answer needs, and run them all:

```python
from agentcrux import Case, evaluate, get_judge_provider
from agentcrux.evaluation import contains_number, judged, used_tool

judge = get_judge_provider(llm=llm)
cases = [
    Case("What did I pay for order 7?", [contains_number(1250), used_tool("find_order")]),
    Case(
        "Can I return a used lamp?",
        [judged("Says that used items can't be returned", by=judge)],
    ),
]
report = evaluate(lambda question: run_tools(llm, question, [find_order]), cases)
print(report)
```

```text
PASS  What did I pay for order 7?
FAIL  Can I return a used lamp?
      not met: judged: Says that used items can't be returned (It says "Yes, of course!")
      answer: Yes, of course!

1 of 2 passed (50%), 2.1 s on average
```

| Check | Passes if the answer |
| --- | --- |
| `contains(text)`, `matches(pattern)` | has this text, or fits this regular expression |
| `contains_number(9125)` | has this number, also when written as 9,125.00 |
| `used_tool(name)`, `avoided_tool(name)` | came with, or without, a call to this tool |
| `cost_under(0.05)`, `faster_than(10)` | was cheap or quick enough; cost needs `pricing` |
| `judged(rule, by=judge)` | follows the rule, according to a model |
| your own function | makes it return True; it gets an `Answer` |

- **Which to use:** exact checks are free, and always decide the same. Keep `judged()` for answers
  that can be worded in many ways. A judge costs a model call and is sometimes wrong, so read some
  of its reasons. It doesn't see what tools found, and doesn't know what is true: put the facts in
  the rule.
- **Tools really run,** so give the agent test versions of those that send, buy or delete things.
- **Compare:** `print(compare({"old prompt": report1, "new prompt": report2}))` shows reports side by
  side.
- **How sure it is:** answers vary, so ask each question several times with `repeat=5`. With few
  questions, a small difference between two reports may be chance.
- **Speed:** `parallel=4` asks four questions at once, if your agent and tools can handle that. For
  async agents there is `aevaluate()`.
- **In CI:** end your script with `sys.exit(not report.ok)`.
- **Keep it:** save `report.model_dump_json()`, and load it with `Report.model_validate_json()`. It
  has the questions and answers in it, which may be private.
- **When something breaks:** an agent that fails is reported as `ERROR`, and so is a check that
  couldn't decide. The other cases still run.
- **Teams:** `used_tool()` sees the main agent's calls, not those its helpers make.

Example: [`evaluate_agent.py`](https://github.com/ashlabx/agentcrux/blob/main/python/examples/evaluate_agent.py).

## Design

Every layer has the same shape:

| File | Role |
| --- | --- |
| `base.py` | The abstract base class and its data types |
| `<name>_provider.py` | One implementation of that class |
| `factory.py` | `get_<layer>_provider(config)`, which picks a provider by name |

### Hooks

You can run your own code before and after each call, to log it, change it or stop it:

```python
import re

from agentcrux import Call
from agentcrux.memory import HookedMemoryProvider


def hide_numbers(call: Call) -> Call | None:
    if call.operation == "add":
        return call.replace(text=re.sub(r"\d{6,}", "[number]", call.arguments["text"]))


memory = HookedMemoryProvider(memory, before=hide_numbers)
```

| Layer | How |
| --- | --- |
| `memory`, `conversations`, `knowledge`, `embedding`, `code_execution`, judges | `Hooked...Provider(provider, before=..., after=...)`, as above |
| `llm` | `HookedLLMProvider`, whose hooks get the request and the response |
| `tools` | `before` and `after` in [`run_tools()`](#giving-a-model-tools) |
| `knowledge`, for the text of documents | `before_store` in `get_knowledge_provider()` |

- `before(call)` returns a changed call or None, or raises an error to stop it.
- `after(call, result, error)` returns a changed result or None. It also runs when a call fails.
- Hooks can be async functions if you use the async methods, except `before_store`.
- `before_store(source, sections)` returns the sections to keep, or raises `DocumentError` to refuse
  the document. After changing it, start a new knowledge file, as unchanged documents aren't read
  again.
- `context`, `metrics` and `observability` have no hooks. What `context` leaves of a conversation
  goes through the `llm` hooks.

Ground rules:

- **No identity or tenancy.** No API takes a user or tenant.
- **Small core.** Third-party SDKs are optional extras.
- **Runs locally by default.** Every layer has a provider that needs no server.

## Development

```sh
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest
```

To see which lines the tests miss, run `coverage run -m pytest`, `coverage combine` and
`coverage report` from `.venv/bin`. The build fails below 95%.

To send a change, see the
[contributing guide](https://github.com/ashlabx/agentcrux/blob/main/CONTRIBUTING.md).

## License

[Apache 2.0](https://github.com/ashlabx/agentcrux/blob/main/python/LICENSE)
