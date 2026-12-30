# Contributing to agentcrux

Thank you for helping. Bug reports, fixes, documentation and real-world trials are all welcome.

## Reporting a problem or an idea

[Open an issue](https://github.com/ashlabx/agentcrux/issues). For a bug, include:

- what you did, ideally as a short program we can run
- what happened, with the full error, and what you expected
- your versions of agentcrux and Python, and your operating system

Remove keys, tokens and private text first. **For a security problem, don't open an issue:** see the
[security policy](SECURITY.md).

It also helps to hear that something works, above all with OpenAI, Gemini, Amazon Bedrock, or an MCP
server or A2A agent we haven't tried.

## Before a large change

Open an issue first, so that nobody spends time on something that doesn't fit. Small fixes can go
straight to a pull request. These rules decide what fits:

- **It runs locally by default.** No layer may need a server or an account to get started.
- **The core stays small.** It depends only on pydantic. Anything else is an optional extra, and is
  imported only when it is used.
- **No users, tenants or permissions.** Programs that need them can add them around agentcrux.
- **Safe by default.** Tools that can do harm ask first, and telemetry leaves out prompts and replies
  unless told otherwise.

## Setting up

You need Python 3.11 or later. [Fork the repository](https://github.com/ashlabx/agentcrux/fork) and
clone your fork, then:

```sh
cd agentcrux/python
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -e ".[dev]" ruff==0.17.8
pytest
```

The tests need no keys and make no calls to real models. Those that run code in containers are
skipped unless Docker is running.

## How the code is laid out

Each layer has a folder in `python/src/agentcrux`, and most are built the same way:

| File | What it holds |
| --- | --- |
| `base.py` | The interface, and the types it uses |
| `<name>_provider.py` | One way of doing it, such as `sqlite_provider.py` |
| `factory.py` | `get_<layer>_provider()`, which picks a provider from the config |
| `hooks.py` | Running the user's own code before and after each call |

The folders `workflows`, `app` and `cli` are built on the layers, and have no providers.
[How it is built](python/docs/design.md) says more.

To add a provider, write its file, name it in `factory.py`, and add an extra to `pyproject.toml` if
it needs a package. Check that the package's license allows use in an Apache-2.0 project.

## Making a pull request

1. Add tests. A fix needs one that fails without it.
2. Update the [guide](python/docs/README.md) if people will notice the change.
3. Write comments for somebody new to the code: say why, not what.
4. Run what the build runs, in the `python` folder:

   ```sh
   ruff check
   ruff format
   coverage run -m pytest
   coverage combine
   coverage report        # fails below 95%
   ```

5. Say in the pull request what changes for users, and what you couldn't test.

The build runs the tests on Linux and Windows with several versions of Python. All of its checks must
pass before a pull request can be merged.

The maintainer, [ashlabx](https://github.com/ashlabx), reviews every pull request and decides what is
merged and released.

By contributing, you agree that your work is under the project's [license](LICENSE), Apache 2.0.
