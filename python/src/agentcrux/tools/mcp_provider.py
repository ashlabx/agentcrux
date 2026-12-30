"""Tools from an MCP server. Needs the `mcp` extra.

    # a program that is started for you
    McpToolProvider(command=["npx", "-y", "some-mcp-server"], trusted=["read_file"])

    # a server that is already running
    McpToolProvider(url="https://example.com/mcp", headers={"Authorization": f"Bearer {token}"})

The connection is opened on first use and kept until close(), or the end of a
`with` block. After it breaks, the next use opens a new one. Calls are never
repeated, as the server may have acted on them already.
"""

import asyncio
import re
import threading
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from jsonschema.exceptions import SchemaError
from jsonschema.validators import validator_for
from mcp import Client, ConnectionClosedError, SessionNotFoundError, StdioServerParameters
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.types import CallToolResult
from referencing import Registry
from referencing.exceptions import Unresolvable

from ..errors import ConfigError, ToolConnectionError
from ..llm import Tool
from .base import InvalidArguments, ToolProvider, ToolResult


class McpToolProvider(ToolProvider):
    def __init__(
        self,
        *,
        command: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        url: str | None = None,
        headers: Mapping[str, str] | None = None,
        only: Iterable[str] | None = None,
        trusted: Iterable[str] = (),
        repeatable: Iterable[str] = (),
        prefix: str = "",
        connect_timeout: float = 30,
    ) -> None:
        """Give either `command` or `url`.

        env         environment variables for the command. It sees only these and a
                    few basic ones like PATH, not the rest of yours
        only        the tools to offer. By default, all of them
        trusted     tools that may run without approval
        repeatable  tools that may simply run again if the program stopped while they
                    ran, such as those that only look something up
        prefix      put before every tool's name, to tell servers apart

        `only`, `trusted` and `repeatable` take names as the server gives them,
        without the prefix.
        """
        if (command is None) == (url is None):
            raise ConfigError("an MCP server needs either `command` or `url`")
        if isinstance(command, str) or command == []:
            raise ConfigError('`command` must be a list, e.g. ["npx", "-y", "some-mcp-server"]')
        for option, value in (("only", only), ("trusted", trusted), ("repeatable", repeatable)):
            if isinstance(value, str):
                raise ConfigError(f"`{option}` must be a list of tool names")
        if url is not None and (env or cwd):
            raise ConfigError("`env` and `cwd` are only for `command`")
        if command is not None and headers:
            raise ConfigError("`headers` is only for `url`")
        self._command = list(command or [])
        self._env = dict(env or {})
        self._cwd = cwd
        self._url = url
        self._headers = dict(headers or {})
        self._only = None if only is None else set(only)
        self._trusted = set(trusted)
        self._repeatable = set(repeatable)
        self._prefix = prefix
        self._connect_timeout = connect_timeout
        # Leaves out the arguments and the URL's query, which may hold secrets.
        self._label = self._command[0] if self._command else urlsplit(url).netloc
        self._tools: dict[str, Any] = {}
        self._connection: _Connection | None = None
        self._lock = threading.Lock()

    # --- the ToolProvider interface

    def list_tools(self) -> list[Tool]:
        return self._submit(self._list).result()

    async def alist_tools(self) -> list[Tool]:
        return await asyncio.wrap_future(self._submit(self._list))

    def needs_approval(self, name: str) -> bool:
        return name not in self._tools or self._tools[name].name not in self._trusted

    def is_repeatable(self, name: str) -> bool:
        return name in self._tools and self._tools[name].name in self._repeatable

    def check_arguments(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        schema = self._tools[name].input_schema
        try:
            validator = validator_for(schema)
            validator.check_schema(schema)
            # The empty registry keeps a schema from making us fetch URLs.
            errors = list(validator(schema, registry=Registry()).iter_errors(arguments))
        except (SchemaError, Unresolvable):
            return arguments  # the server checks them too
        if errors:
            raise InvalidArguments(
                "; ".join(
                    f"{'.'.join(map(str, error.absolute_path)) or 'arguments'}: {error.message}"
                    for error in errors
                )
            )
        return arguments

    def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name not in self._tools:
            return ToolResult(output=f"There is no tool named {name!r}.", error="unknown_tool")
        return self._submit(lambda client: self._call(client, name, arguments)).result()

    async def acall_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        if name not in self._tools:
            return ToolResult(output=f"There is no tool named {name!r}.", error="unknown_tool")
        running = self._submit(lambda client: self._call(client, name, arguments))
        return await asyncio.wrap_future(running)

    # --- requests, which run in the connection's thread

    async def _list(self, client: Client) -> list[Tool]:
        found: list[Any] = []
        cursor = None
        while True:
            page = await client.list_tools(cursor=cursor, cache_mode="refresh")
            found += page.tools
            cursor = page.next_cursor
            if not cursor:
                break
        named = (self._only or set()) | self._trusted | self._repeatable
        missing = named - {tool.name for tool in found}
        if missing:
            raise ConfigError(f"{self._label} has no tools named: {', '.join(sorted(missing))}")
        tools: dict[str, Any] = {}
        for tool in found:
            if self._only is not None and tool.name not in self._only:
                continue
            # MCP allows names that model APIs don't.
            name = re.sub(r"[^a-zA-Z0-9_-]", "_", self._prefix + tool.name)[:64]
            if name in tools:
                raise ConfigError(f"{self._label} has two tools that would be named {name!r}")
            tools[name] = tool
        self._tools = tools
        return [
            Tool(
                name=name,
                description=tool.description or tool.title or tool.name,
                input_schema=tool.input_schema,
            )
            for name, tool in tools.items()
        ]

    async def _call(self, client: Client, name: str, arguments: dict[str, Any]) -> ToolResult:
        try:
            result = await client.call_tool(self._tools[name].name, arguments)
        except (ConnectionClosedError, SessionNotFoundError):
            raise
        except Exception as exc:
            return ToolResult(output=f"{type(exc).__name__}: {exc}", error="failed")
        return ToolResult(output=_read(result), error="failed" if result.is_error else None)

    # --- the connection

    def _submit(self, request: Callable[[Client], Awaitable[Any]]) -> "Future[Any]":
        with self._lock:
            running = self._connection and self._connection.submit(request)
            if not running:
                self._connection = _Connection(
                    self._open_client(), self._label, self._connect_timeout
                )
                # Closes it if this provider is forgotten, or the program ends.
                weakref.finalize(self, self._connection.close)
                running = self._connection.submit(request)
                # Only now, as a connection can fail before a request gets to it.
                self._connection.start()
            return running

    def _open_client(self) -> AbstractAsyncContextManager[Client]:
        if self._url is None:
            command, *args = self._command
            return Client(
                StdioServerParameters(command=command, args=args, env=self._env, cwd=self._cwd)
            )
        return _http_client(self._url, self._headers)

    def close(self) -> None:
        """Disconnect, and stop the server if it was started from `command`."""
        with self._lock:
            connection, self._connection = self._connection, None
        if connection:
            connection.close()

    def __enter__(self) -> "McpToolProvider":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    async def __aenter__(self) -> "McpToolProvider":
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await asyncio.to_thread(self.close)


class _Connection:
    """Runs a client in a thread with its own event loop, so that both sync and
    async callers, from any loop, can share it."""

    def __init__(
        self, manager: AbstractAsyncContextManager[Client], label: str, timeout: float
    ) -> None:
        self._manager = manager
        self._label = label
        self._timeout = timeout
        self._client: Future[Client] = Future()
        self._loop = asyncio.new_event_loop()
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._lock = threading.Lock()
        self._ended = False
        self._thread = threading.Thread(target=self._run, name="agentcrux-mcp", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def submit(self, request: Callable[[Client], Awaitable[Any]]) -> "Future[Any] | None":
        """Start a request, or return None if the connection is ending."""
        with self._lock:
            if self._ended or self._stop.is_set():
                return None
            return asyncio.run_coroutine_threadsafe(self._request(request), self._loop)

    def close(self) -> None:
        with self._lock:
            if not self._ended:
                self._loop.call_soon_threadsafe(self._end)
        self._thread.join(timeout=10)

    # --- the rest runs in the connection's thread

    def _run(self) -> None:
        with asyncio.Runner(loop_factory=lambda: self._loop) as runner:
            runner.run(self._hold())

    async def _hold(self) -> None:
        self._task = asyncio.current_task()
        # The client must be closed by the task that opened it, so one task does both.
        try:
            async with asyncio.timeout(self._timeout) as limit, self._manager as client:
                limit.reschedule(None)
                self._client.set_result(client)
                await self._stop.wait()
        except asyncio.CancelledError:
            self._fail(ConnectionError("it was closed"))
        except Exception as exc:
            self._fail(exc)
        with self._lock:
            self._ended = True
        # Every request submitted so far must get its answer before the loop goes away.
        # Its task may not have started yet, but does so ahead of this one.
        await asyncio.sleep(0)
        if waiting := asyncio.all_tasks() - {self._task}:
            await asyncio.wait(waiting, timeout=1)

    def _fail(self, exc: Exception) -> None:
        if not self._client.done():
            self._client.set_exception(exc)

    def _end(self) -> None:
        self._stop.set()
        if self._task and not self._client.done():  # still connecting
            self._task.cancel()

    async def _request(self, request: Callable[[Client], Awaitable[Any]]) -> Any:
        try:
            client = await asyncio.shield(asyncio.wrap_future(self._client))
        except Exception as exc:
            raise ToolConnectionError(
                f"couldn't connect to the MCP server {self._label}: {_reason(exc)}"
            ) from exc
        try:
            return await request(client)
        except (ConnectionClosedError, SessionNotFoundError, asyncio.CancelledError) as exc:
            if isinstance(exc, asyncio.CancelledError) and not self._ended:
                raise  # the caller gave up on this request
            self._end()
            raise ToolConnectionError(
                f"lost the connection to the MCP server {self._label}. "
                "It may have acted on the request."
            ) from exc


@asynccontextmanager
async def _http_client(url: str, headers: dict[str, str]) -> AsyncIterator[Client]:
    async with create_mcp_http_client(headers=headers) as http:
        transport = streamable_http_client(url, http_client=http, keep_open_on_network_error=True)
        async with Client(transport) as client:
            yield client


def _reason(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup):
        exc = exc.exceptions[0]
    if isinstance(exc, TimeoutError):
        return "it took too long to answer"
    return str(exc) or type(exc).__name__


def _read(result: CallToolResult) -> Any:
    """A result as text. What can't be shown as text is mentioned, not dropped."""
    parts = []
    for block in result.content:
        if block.type == "text":
            parts.append(block.text)
        elif block.type in ("image", "audio"):
            parts.append(f"[{block.type} not shown: {block.mime_type}]")
        elif block.type == "resource_link":
            parts.append(f"[link: {block.name} {block.uri}]")
        elif hasattr(block.resource, "text"):
            parts.append(block.resource.text)
        else:
            parts.append(f"[file not shown: {block.resource.uri}]")
    if not parts and result.structured_content is not None:
        return result.structured_content
    return "\n".join(parts)
