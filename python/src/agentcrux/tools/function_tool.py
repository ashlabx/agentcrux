"""Turns a Python function into a tool."""

import asyncio
import inspect
import re
from collections.abc import Callable
from typing import Any, get_type_hints, overload

from pydantic import ConfigDict, Field, ValidationError, create_model

from ..errors import ConfigError
from ..llm import Tool
from ._threads import in_thread
from .base import InvalidArguments

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _read_docstring(function: Callable[..., Any]) -> tuple[str, dict[str, str]]:
    """Split a docstring into a description and its "Args:" entries."""
    description: list[str] = []
    arguments: dict[str, str] = {}
    in_arguments, indent, current = False, None, ""
    for line in (inspect.getdoc(function) or "").splitlines():
        if line.strip() in ("Args:", "Arguments:", "Parameters:"):
            in_arguments, indent = True, None
        elif not in_arguments:
            description.append(line)
        elif line.strip():
            depth = len(line) - len(line.lstrip())
            if depth == 0:  # the next section
                in_arguments = False
                description.append(line)
                continue
            indent = depth if indent is None else indent
            entry = re.match(r"\s*\*{0,2}(\w+)\s*(?:\([^)]*\))?:\s*(.*)", line)
            if entry and depth == indent:
                current = entry[1]
                arguments[current] = entry[2]
            elif current:
                arguments[current] = f"{arguments[current]} {line.strip()}".strip()
    return "\n".join(description).strip(), arguments


def _drop_titles(schema: Any) -> Any:
    """Remove the titles pydantic generates, which only repeat the names."""
    if isinstance(schema, list):
        return [_drop_titles(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    cleaned = {}
    for key, value in schema.items():
        if key in ("properties", "$defs"):  # here the keys are names, not keywords
            cleaned[key] = {name: _drop_titles(item) for name, item in value.items()}
        elif key in ("default", "const", "enum", "examples"):
            cleaned[key] = value
        elif key != "title":
            cleaned[key] = _drop_titles(value)
    return cleaned


class FunctionTool:
    """A function the model can call. It can still be called as usual."""

    has_time_limit = True

    def __init__(
        self,
        function: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        needs_approval: bool = False,
        repeatable: bool = False,
    ) -> None:
        self.function = function
        self.name = name or getattr(function, "__name__", type(function).__name__)
        self.needs_approval = needs_approval
        self.repeatable = repeatable
        self.__doc__ = function.__doc__
        if not _NAME.fullmatch(self.name):
            raise ConfigError(
                f"{self.name!r} can't be a tool name: use up to 64 letters, digits, '_' or '-'"
            )
        documented, arguments = _read_docstring(function)
        self.description = description or documented
        if not self.description:
            raise ConfigError(f"tool {self.name!r} needs a docstring, so the model knows its use")
        self._names, self._model = self._read_signature(arguments)
        self.input_schema = _drop_titles(self._model.model_json_schema())
        self.input_schema.setdefault("properties", {})

    def _read_signature(self, descriptions: dict[str, str]) -> tuple[dict[str, str], Any]:
        try:
            hints = get_type_hints(self.function, include_extras=True)
        except NameError as exc:
            raise ConfigError(
                f"tool {self.name!r} has a type hint that can't be read: {exc}"
            ) from exc
        names: dict[str, str] = {}
        fields: dict[str, Any] = {}
        for name, parameter in inspect.signature(self.function).parameters.items():
            if parameter.kind not in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                raise ConfigError(f"tool {self.name!r} can't use *args, **kwargs or '/'")
            if name not in hints:
                raise ConfigError(
                    f"tool {self.name!r} needs a type hint for {name!r}"
                    + (" (to use a method, pass tool(instance.method))" if name == "self" else "")
                )
            options: dict[str, Any] = {"alias": name}
            if name in descriptions:
                options["description"] = descriptions[name]
            if parameter.default is not parameter.empty:
                options["default"] = parameter.default
            # pydantic reserves some field names, so parameters are known by aliases.
            field = f"argument_{len(names)}"
            names[field] = name
            fields[field] = (hints[name], Field(**options))
        config = ConfigDict(extra="forbid", arbitrary_types_allowed=False)
        try:
            return names, create_model(self.name, __config__=config, **fields)
        except Exception as exc:
            raise ConfigError(f"tool {self.name!r} has an unsupported type hint: {exc}") from exc

    def _validate(self, arguments: dict[str, Any]) -> Any:
        try:
            return self._model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, error['loc'])) or 'arguments'}: {error['msg']}"
                for error in exc.errors()
            )
            raise InvalidArguments(problems) from exc

    def check_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """The arguments as plain JSON values, converted to the declared types."""
        validated = self._validate(arguments)
        return validated.model_dump(mode="json", by_alias=True, exclude_unset=True)

    def _keywords(self, arguments: dict[str, Any]) -> dict[str, Any]:
        validated = self._validate(arguments)
        return {
            name: getattr(validated, field)
            for field, name in self._names.items()
            if field in validated.model_fields_set
        }

    def run(self, arguments: dict[str, Any]) -> Any:
        """Call the function with a model's arguments."""
        result = self.function(**self._keywords(arguments))
        if inspect.isawaitable(result):

            async def wait() -> Any:
                return await result

            return asyncio.run(wait())
        return result

    async def arun(self, arguments: dict[str, Any]) -> Any:
        """Async version of run(). A function that isn't async runs in a thread."""
        keywords = self._keywords(arguments)
        if inspect.iscoroutinefunction(self.function):
            return await self.function(**keywords)
        result = await asyncio.wrap_future(in_thread(lambda: self.function(**keywords)))
        return await result if inspect.isawaitable(result) else result

    def definition(self) -> Tool:
        """What the model is told about this tool."""
        return Tool(name=self.name, description=self.description, input_schema=self.input_schema)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.function(*args, **kwargs)


@overload
def tool(function: Callable[..., Any], /) -> FunctionTool: ...


@overload
def tool(
    *,
    name: str | None = None,
    description: str | None = None,
    needs_approval: bool = False,
    repeatable: bool = False,
) -> Callable[[Callable[..., Any]], FunctionTool]: ...


def tool(function: Callable[..., Any] | None = None, /, **options: Any) -> Any:
    """Make a function available to a model.

        @tool
        def get_weather(city: str) -> str:
            \"""Get the current weather.

            Args:
                city: The city's name, in English.
            \"""

    The type hints become the tool's schema, and the docstring its description.
    Use @tool(needs_approval=True) for anything that deletes, sends, buys or
    otherwise can't be undone.

    Use @tool(repeatable=True) if running it twice does no harm, such as for a
    search. If the program stops while it runs, a run that is continued then runs it
    again without asking.
    """
    if function is not None:
        return FunctionTool(function, **options)
    return lambda function: FunctionTool(function, **options)
