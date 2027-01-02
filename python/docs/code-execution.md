# Code execution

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
- **Your own functions** don't need Docker. [Lock them in](tools.md#locking-a-tool-in) instead.
- **Python only,** and there is no way to run it without Docker.

Example: [`run_code.py`](../examples/run_code.py).

[All pages](README.md)
