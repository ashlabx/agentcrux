# agentcrux console

One page for all your [agentcrux](https://github.com/ashlabx/agentcrux) projects on this computer.
See what your workflows did, and answer the questions they wait for. No account is needed, and
nothing leaves your computer.

> **Early version.** It shows [workflows](../python/docs/workflows.md), and not yet agents that run
> outside one.

It is a program of its own. Your agents don't need it, and carry on when it isn't running.

## Start

It isn't on PyPI yet. From a copy of this repository, in the `console` folder:

```sh
uv venv
uv pip install -e ../python -e .
source .venv/bin/activate
agentcrux-console add path/to/your/project
agentcrux-console
```

`add` takes the folder with the project's `workflows.db`, or the file or URL that DBOS uses. The
second command opens the page. Its address stays the same, so you can bookmark it. Projects that
you add later show up by themselves.

## What it shows

- **Inbox:** every question, from all projects, with what the run found so far. After you answer,
  you have five seconds to undo it.
- **Answered:** the answers you gave here. The console can't tell who gave them.
- **Runs:** search them, and open one to see its steps, the agents' messages and tool calls.

## Good to know

- **An answer can release a payment.** The page only listens on this computer, and only opens with
  the address that the command prints. Keep that address to yourself.
- **Only add projects that you trust.** DBOS keeps its records in a form that can run code when it is
  read.
- **An answer is saved even if the project isn't running.** The run goes on once you start it.
- **"Not finished"** can mean that a run is busy, or that its program has stopped. DBOS doesn't
  record which.
- **Costs** leave out what was spent before a crash.
- Its own file is `~/.agentcrux/console.db`, or in the folder you name with `--home`.
