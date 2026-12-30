"""The agents of a config, and everything that they need to run."""

import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast, overload

from dbos import DBOS
from pydantic import BaseModel

from ..config import ConversationsLayerConfig, LLMLayerConfig, ObservabilityLayerConfig
from ..conversations import get_conversation_provider
from ..errors import ConfigError, MissingDependencyError
from ..llm import LLMProvider, Message, get_llm_provider
from ..observability import ObservabilityProvider, get_observability_provider
from ..tools.function_tool import FunctionTool
from ..workflows import AgentResult, agent_step, serve
from .config import FILE, AgentConfig, AppConfig, read_config
from .loading import choose_tools, load_module

F = TypeVar("F", bound=Callable[..., Any])
M = TypeVar("M", bound=BaseModel)


class Agent:
    """An agent from the config. Call it from a workflow, like a function."""

    def __init__(
        self, name: str, config: AgentConfig, llm: LLMProvider, tools: list[Any], app: "App"
    ) -> None:
        self.name, self.config, self.llm, self.tools, self._app = name, config, llm, tools, app

        def workflow(task: str, history: Sequence[Message] = (), schema: Any = None) -> Any:
            run = self._run(task, history, schema)
            return run.text if schema is None else run.output

        workflow.__doc__ = config.about
        self.workflow = DBOS.workflow(name=name)(workflow)

    @overload
    def __call__(self, task: str, history: Sequence[Message] = (), *, output: type[M]) -> M: ...
    @overload
    def __call__(self, task: str, history: Sequence[Message] = ()) -> str: ...
    def __call__(self, task: Any, history: Any = (), *, output: Any = None) -> Any:
        """Give it a task, and get its answer, as text or as an `output` model."""
        run = self._run(task, history, output)
        return run.text if output is None else run.output

    def _run(self, task: str, history: Sequence[Message], schema: Any) -> AgentResult:
        return agent_step(
            self.llm,
            [*history, Message.user(task)],
            self.tools,
            system=self.config.instructions,
            max_rounds=self.config.max_rounds,
            output_schema=schema,
            name=self.name,
            chats=self._app.chats,
            observability=self._app.observability,
        )


class _Agents(dict[str, Agent]):
    """The agents by name, as app.agents.writer or app.agents["writer"]."""

    def __missing__(self, name: str) -> Agent:
        raise ConfigError(f"there is no agent {name!r} in the config, only: {', '.join(self)}")

    def __getattr__(self, name: str) -> Agent:
        if name.startswith("__"):
            raise AttributeError(name)
        return self[name]


class App:
    """The agents of a config, and everything that they need to run.

    config    what agentcrux.toml contains
    tools     the functions that it names, by name
    folder    where to keep the files, workflows.db and conversations.db
    """

    def __init__(
        self, config: AppConfig, tools: Mapping[str, Any] | None = None, folder: str | Path = "."
    ) -> None:
        self.config = config
        self.folder = Path(folder).absolute()
        self.name = config.name or self.folder.name.lower()
        if not re.fullmatch(r"[a-z0-9_-]{3,30}", self.name):
            raise ConfigError(
                f"the name {self.name!r} must have 3 to 30 characters, of a-z, 0-9, - and _. "
                f"Set `name` in {FILE}"
            )
        self.observability = self._observability()
        self.chats = get_conversation_provider(
            ConversationsLayerConfig(path=self.folder / "conversations.db")
        )
        self.workflows: list[Callable[..., Any]] = []
        self._llms: dict[str, LLMProvider] = {}
        self.agents = _Agents()
        for name, agent in config.agents.items():
            llm = self._llm(os.environ.get("AGENTCRUX_MODEL") or agent.model or config.model)
            found = choose_tools(name, agent, tools or {})
            self.agents[name] = Agent(name, agent, llm, found, self)

    @classmethod
    def from_config(cls, file: str | Path = FILE) -> "App":
        """Read the config, and the functions in tools.py next to it."""
        file = Path(file).absolute()
        config = read_config(file)
        tools = {}
        if (file.parent / "tools.py").is_file():
            tools = vars(load_module("tools", file.parent))
        return cls(config, tools, file.parent)

    def workflow(self, function: F) -> F:
        """Make a function a workflow, which goes on where it was after a crash.

        You can chat with it. It gets the message, and the earlier ones if it has
        a `history` parameter. It must do the same again if its steps return the same, so put
        everything else into steps, or into functions made by run_once().
        """
        if function.__name__ in self.agents:
            raise ConfigError(f"{function.__name__} is the name of an agent already")
        made = DBOS.workflow(name=function.__name__)(function)
        self.workflows.append(made)
        return cast(F, made)

    def step(self, function: F) -> F:
        """Make a function, or a tool, a step whose result is kept. After a crash it runs again."""
        plain = function.function if isinstance(function, FunctionTool) else function
        return cast(F, DBOS.step(name=plain.__name__)(plain))

    def together(self, *parts: Agent | Callable[..., Any], task: Any) -> list[Any]:
        """Give the same task to several agents or workflows at the same time."""
        return self._all([(part, task, None) for part in parts], None)

    def each(
        self,
        part: Agent | Callable[..., Any],
        tasks: Sequence[Any],
        *,
        output: type[BaseModel] | None = None,
    ) -> list[Any]:
        """Give an agent or a workflow several tasks at the same time."""
        # The class stays here, as what DBOS keeps must be readable for other programs.
        schema = output.model_json_schema() if output else None
        return self._all([(part, task, schema) for task in tasks], output)

    def _all(self, work: list[tuple[Any, Any, Any]], output: type[BaseModel] | None) -> list[Any]:
        running = []
        for part, task, schema in work:
            if isinstance(part, Agent):
                running.append(DBOS.start_workflow(part.workflow, task, (), schema))
            elif schema is not None:
                raise ConfigError("only an agent can have an `output`")
            else:
                running.append(DBOS.start_workflow(part, task))
        results = [one.get_result() for one in running]
        return [output.model_validate(result) for result in results] if output else results

    def start(self) -> None:
        """Start DBOS. It goes on with the runs that were interrupted."""
        DBOS(
            config={
                "name": self.name,
                "system_database_url": f"sqlite:///{(self.folder / 'workflows.db').as_posix()}",
                "log_level": "WARNING",
                "run_admin_server": False,  # its port is the same for every program
            }
        )
        DBOS.launch()
        old = [
            run.workflow_id
            for run in DBOS.list_workflows(status="PENDING", has_parent=False, load_input=False)
            if run.app_version != DBOS.application_version
        ]
        if old:
            print(
                f"The workflow's code has changed, so these unfinished runs don't go on: "
                f"{', '.join(old)}. They will if you undo the change."
            )

    def stop(self) -> None:
        """Stop, without waiting for runs that wait for a person. They go on next time."""
        DBOS.destroy(workflow_completion_timeout_sec=1)
        self.observability.shutdown()

    def __enter__(self) -> "App":
        self.start()
        return self

    def __exit__(self, *error: object) -> None:
        self.stop()

    def serve(self) -> None:
        """Run what other programs ask for, until Ctrl-C, as offer() in agentcrux.workflows says."""
        with self:
            serve(*self.offered())

    def offered(self) -> list[Callable[..., Any]]:
        """What to talk to: its workflows, or else one for each agent."""
        return self.workflows or [agent.workflow for agent in self.agents.values()]

    def _llm(self, name: str) -> LLMProvider:
        if name not in self._llms:
            config = self.config.models.get(name)
            if config is None:
                provider, colon, model = name.partition(":")
                if not colon:
                    known = ", ".join(self.config.models) or "none"
                    raise ConfigError(
                        f"the model {name!r} is neither like anthropic:claude-opus-5-6 nor one "
                        f"of `models` ({known})"
                    )
                config = LLMLayerConfig(provider=provider, model=model)
            self._llms[name] = get_llm_provider(config, observability=self.observability)
        return self._llms[name]

    def _observability(self) -> ObservabilityProvider:
        if self.config.observability:
            return get_observability_provider(self.config.observability)
        extra = {"service_name": self.name, "optional": True}
        try:
            return get_observability_provider(
                ObservabilityLayerConfig(provider="otel", extra=extra)
            )
        except MissingDependencyError:
            return get_observability_provider()


def load_app(folder: str | Path = ".") -> App:
    """The app in a folder: the one that its workflow.py makes, or else what the config says."""
    folder = Path(folder).absolute()
    if not (folder / FILE).is_file():
        raise ConfigError(f"there is no {FILE} in {folder}")
    os.chdir(folder)
    if not (folder / "workflow.py").is_file():
        return App.from_config()
    module = load_module("workflow", folder)
    apps = [value for value in vars(module).values() if isinstance(value, App)]
    if len(apps) != 1:
        raise ConfigError("workflow.py must have one app: app = App.from_config()")
    return apps[0]
