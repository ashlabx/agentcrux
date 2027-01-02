"""The agents of a config, and everything that they need to run."""

import inspect
import os
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar, cast, overload

from dbos import DBOS
from pydantic import BaseModel

from ..config import (
    ContextLayerConfig,
    ConversationsLayerConfig,
    LLMLayerConfig,
    ObservabilityLayerConfig,
)
from ..context import ContextProvider, get_context_provider
from ..conversations import get_conversation_provider
from ..errors import ConfigError, MissingDependencyError
from ..llm import LLMProvider, Message, get_llm_provider
from ..metrics import get_metrics_provider
from ..observability import ObservabilityProvider, get_observability_provider
from ..tools.function_tool import FunctionTool
from ..workflows import AgentResult, agent_step, serve
from ..workflows.steps import WorkflowTool
from .config import FILE, AgentConfig, AppConfig, read_config
from .loading import choose_tools, find_function, find_model, load_module
from .spending import AppSpending
from .toolboxes import Toolbox

F = TypeVar("F", bound=Callable[..., Any])
M = TypeVar("M", bound=BaseModel)


class Agent:
    """An agent from the config. Call it from a workflow, like a function."""

    def __init__(
        self,
        name: str,
        config: AgentConfig,
        llm: LLMProvider,
        tools: list[Any],
        app: "App",
        *,
        output: type[BaseModel] | None = None,
        **options: Any,
    ) -> None:
        self.name, self.config, self.llm, self.tools, self._app = name, config, llm, tools, app
        self.output, self._options = output, options

        def workflow(task: str, history: Sequence[Message] = (), schema: Any = None) -> Any:
            # The class stays here, as what DBOS keeps must be readable for other programs.
            if schema is None and self.output:
                schema = self.output.model_json_schema()
            run = self._run(task, history, schema)
            return run.text if schema is None else run.output

        workflow.__doc__ = config.about
        self.workflow = DBOS.workflow(name=name)(workflow)

    @overload
    def __call__(self, task: str, history: Sequence[Message] = (), *, output: type[M]) -> M: ...
    @overload
    def __call__(self, task: str, history: Sequence[Message] = ()) -> Any: ...
    def __call__(self, task: Any, history: Any = (), *, output: Any = None) -> Any:
        """Give it a task, and get its answer, as text or as an `output` model."""
        output = output or self.output
        run = self._run(task, history, output)
        return run.text if output is None else run.output

    def _run(self, task: str, history: Sequence[Message], schema: Any) -> AgentResult:
        return agent_step(
            self.llm,
            [*history, Message.user(task)],
            self.tools,
            output_schema=schema,
            name=self.name,
            chats=self._app.chats,
            stream=True,
            spending=self._app.spending,
            **self.options(),
        )

    def options(self) -> dict[str, Any]:
        """What run_tools() needs to know, apart from the tools."""
        return {
            "max_rounds": self.config.max_rounds,
            "timeout": self.config.timeout,
            "max_result_chars": self.config.max_result_chars,
            "parallel": self.config.parallel,
            "record_content": self.config.record_content,
            "context": self._app.context,
            "observability": self._app.observability,
            "metrics": self._app.metrics,
            **self._options,
        }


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
    tools     the functions and classes that it names, by name
    folder    where to keep the files, such as workflows.db and conversations.db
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
        self.metrics = get_metrics_provider(config.metrics)
        self.chats = get_conversation_provider(
            ConversationsLayerConfig(path=self.folder / "conversations.db")
        )
        self.workflows: list[Callable[..., Any]] = []
        self.spending = None
        if config.max_cost or config.max_cost_per_day:
            self.spending = AppSpending(
                self.folder / "spending.db", config.max_cost, config.max_cost_per_day
            )
        self._llms: dict[str, LLMProvider] = {}
        self.context = self._context()
        tools = tools or {}
        for name in config.tools.keys() & tools.keys():
            if not inspect.ismodule(tools[name]):
                raise ConfigError(f"{name!r} is both in tools.py and in the config's `tools`")
        self.toolboxes = {
            name: Toolbox(
                name,
                section,
                self.folder,
                self.find_llm,
                observability=self.observability,
                metrics=self.metrics,
            )
            for name, section in config.tools.items()
        }
        offers = {name: toolbox.tools for name, toolbox in self.toolboxes.items()}
        self.agents = _Agents()
        for name, agent in config.agents.items():
            self.agents[name] = Agent(
                name,
                agent,
                self.find_llm(os.environ.get("AGENTCRUX_MODEL") or agent.model or config.model),
                choose_tools(name, agent, tools, offers),
                self,
                output=find_model(f"agents.{name}.output", agent.output, tools),
                system=self._instructions(name, agent),
                before=find_function(f"agents.{name}.before", agent.before, tools),
                after=find_function(f"agents.{name}.after", agent.after, tools),
            )
        for name, agent in config.agents.items():
            self.agents[name].tools += self._helpers(name, agent)

    @classmethod
    def from_config(cls, file: str | Path = FILE) -> "App":
        """Read the config, and what it names in tools.py next to it."""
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
        return self._all([(part, task) for part in parts], None)

    def each(
        self,
        part: Agent | Callable[..., Any],
        tasks: Sequence[Any],
        *,
        output: type[BaseModel] | None = None,
    ) -> list[Any]:
        """Give an agent or a workflow several tasks at the same time."""
        return self._all([(part, task) for task in tasks], output)

    def _all(self, work: list[tuple[Any, Any]], output: type[BaseModel] | None) -> list[Any]:
        running: list[tuple[Any, type[BaseModel] | None]] = []
        for part, task in work:
            if isinstance(part, Agent):
                schema = output.model_json_schema() if output else None
                started = DBOS.start_workflow(part.workflow, task, (), schema)
                running.append((started, output or part.output))
            elif output:
                raise ConfigError("only an agent can have an `output`")
            else:
                running.append((DBOS.start_workflow(part, task), None))
        results = [(one.get_result(), model) for one, model in running]
        return [model.model_validate(found) if model else found for found, model in results]

    def start(self) -> None:
        """Read what is new in the documents, and start DBOS. It goes on with the runs that
        were interrupted."""
        for toolbox in self.toolboxes.values():
            toolbox.update()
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
        self.close()

    def close(self) -> None:
        """Let go of servers and files, and send the rest of the telemetry."""
        for toolbox in self.toolboxes.values():
            toolbox.close()
        self.metrics.shutdown()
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

    def find_llm(self, name: str) -> LLMProvider:
        """A model by its name in the config, or as provider:model."""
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
            llm = get_llm_provider(config, observability=self.observability, metrics=self.metrics)
            self._llms[name] = self.spending.watch(llm) if self.spending else llm
        return self._llms[name]

    def _context(self) -> ContextProvider | ContextLayerConfig | None:
        config = self.config.context
        if config is None:
            return None
        found = ContextLayerConfig(**config.model_dump(exclude={"model"}))
        llm = self.find_llm(config.model or self.config.model)
        made = get_context_provider(
            found, llm=llm, observability=self.observability, metrics=self.metrics
        )
        # Without a model of its own, each agent makes one with its own model.
        return made if config.model else found

    def _helpers(self, name: str, agent: AgentConfig) -> list[WorkflowTool]:
        """The other agents that this one may give tasks to."""
        where = f"agents.{name}.agents"
        seen, following = set[str](), list(agent.agents)
        while following:
            other = following.pop()
            if other == name:
                raise ConfigError(f"{where}: {name!r} could end up giving tasks to itself")
            if other not in self.agents:
                raise ConfigError(f"{where}: there is no agent {other!r} in the config")
            if other not in seen:
                seen.add(other)
                following += self.agents[other].config.agents
        for other in agent.agents:
            if not self.agents[other].config.about:
                raise ConfigError(f"{where}: {other!r} needs an `about`, to say what it does")
        return [
            WorkflowTool(
                self.agents[other].workflow,
                name=other,
                description=self.agents[other].config.about,
            )
            for other in agent.agents
        ]

    def _instructions(self, name: str, agent: AgentConfig) -> str:
        if agent.instructions_file is None:
            return agent.instructions
        try:
            text = (self.folder / agent.instructions_file).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise ConfigError(f"agents.{name}.instructions_file: {exc}") from exc
        if not text.strip():
            raise ConfigError(f"agents.{name}.instructions_file: the file is empty")
        return text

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
