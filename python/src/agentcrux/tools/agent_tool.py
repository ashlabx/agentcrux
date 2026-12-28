"""Lets one agent give work to another."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Unpack

from .._telemetry import agent_name
from ..errors import ConfigError
from ..llm import LLMProvider
from .function_tool import FunctionTool
from .runner import EndRun, Runner, ToolOptions, Tools, calling_run

_INHERITED = ("approve", "before", "after", "record_content", "observability", "metrics")


class AgentTool(FunctionTool):
    """An agent that can be used as a tool. Made by agent_tool()."""

    # Its model calls, its tools and its rounds are limited. A limit on the whole
    # would also count the time a person takes to approve something.
    has_time_limit = False

    def __init__(
        self,
        name: str,
        description: str,
        *,
        llm: LLMProvider,
        tools: Tools = (),
        needs_approval: bool = False,
        repeatable: bool = False,
        **options: Unpack[ToolOptions],
    ) -> None:
        def ask(task: str) -> Any:
            """
            Args:
                task: What to do, with everything needed to do it. The agent sees only this,
                    not the conversation so far, and doesn't remember earlier tasks.
            """
            with self._run() as runner:
                *_, last = runner.events(task, self._tools, streaming=False)
                return _answer(last.run)

        super().__init__(
            ask,
            name=name,
            description=description,
            needs_approval=needs_approval,
            repeatable=repeatable,
        )
        for option in ("save", "decisions"):
            if options.get(option) is not None:
                raise ConfigError(f"`{option}` is for the main agent, not for agent_tool()")
        self._llm = llm
        self._tools = tools
        self._options = options
        Runner(llm, **options)  # so that a wrong option is reported now

    async def arun(self, arguments: dict[str, Any]) -> Any:
        task = self._keywords(arguments)["task"]
        with self._run() as runner:
            return _answer(await runner.arun(task, self._tools))

    @contextmanager
    def _run(self) -> Iterator[Runner]:
        parent = calling_run.get()
        options = dict(self._options)
        if parent:
            for option in _INHERITED:
                if options.get(option) is None:
                    options[option] = getattr(parent, option)
        runner = Runner(self._llm, **options, parent=parent, can_pause=False)
        outer = agent_name.get()
        name = agent_name.set(f"{outer}/{self.name}" if outer else self.name)
        calling = calling_run.set(None)
        try:
            yield runner
        except Exception as exc:
            if parent and (runner.fatal or isinstance(exc, ConfigError)):
                raise EndRun(exc) from exc
            raise
        finally:
            calling_run.reset(calling)
            agent_name.reset(name)
            if parent:
                parent.helpers += runner.replies()


def _answer(run: Any) -> Any:
    return run.text if run.output is None else run.output


def agent_tool(
    name: str,
    description: str,
    *,
    llm: LLMProvider,
    tools: Tools = (),
    needs_approval: bool = False,
    repeatable: bool = False,
    **options: Unpack[ToolOptions],
) -> AgentTool:
    """Make an agent that another agent can use as a tool.

        researcher = agent_tool(
            "researcher", "Finds facts on the web.", llm=llm, tools=[search_web]
        )
        run_tools(llm, "Write a report on Oslo", [researcher])

    The main agent sends it a task and gets its final answer. It sees only that
    task, and starts afresh each time. Asked for together, several agents work at
    the same time.

    name            what the agent is called, for the model and in telemetry
    description     what it can do, so that the model knows when to use it
    needs_approval  ask before giving it a task
    repeatable      whether it may start over if the program stopped while it worked.
                    Only if none of its tools does harm when run twice
    options         the other arguments of run_tools(), such as `system`

    `approve`, `before`, `after`, `observability`, `metrics` and `record_content`
    are taken from the main agent unless given here. `call.agent` tells hooks and
    `approve` which agent is calling.

    If it fails, the main agent is told and carries on. An error in a hook or in the
    configuration ends the main run instead. It can't be paused halfway, so `approve`
    may not return LATER for the tools it uses.

    It can also be called like a function: researcher("When was Oslo founded?").
    """
    return AgentTool(
        name,
        description,
        llm=llm,
        tools=tools,
        needs_approval=needs_approval,
        repeatable=repeatable,
        **options,
    )
