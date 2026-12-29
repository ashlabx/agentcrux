"""The web server of the console.

An answer can release a payment, so only the person who started it may give one. It
listens on this computer only, and every request for data needs a secret that is in the
address it prints. So neither other users of the computer nor other websites get in.
"""

import json
import os
import secrets
import sqlite3
import zlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

from agentcrux import AgentCruxError

from .console import Console

_FILES = {
    "/": ("index.html", "text/html"),
    "/console.css": ("console.css", "text/css"),
    "/console.js": ("console.js", "text/javascript"),
}
_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}
_LARGEST = 1_000_000
_LARGEST_TRACES = 50_000_000
_PROTOBUF = "application/x-protobuf"
_RECEIVED = ("/v1/traces", "/v1/logs", "/v1/metrics")
"""Metrics are taken and dropped, as the traces have the same numbers. Refusing them would
make programs complain."""
PORT = 4318
"""Where programs send OpenTelemetry data unless told otherwise."""


def _answer(console: Console, data: Any) -> None:
    console.answer(data["project"], data["workflow_id"], data["question_id"], data["answer"])


def _add(console: Console, data: Any) -> dict[str, Any]:
    return console.add(data["file"], data["name"])


def _remove(console: Console, data: Any) -> None:
    console.remove(data["name"])


def _say(console: Console, data: Any) -> dict[str, Any]:
    return console.say(data["project"], data["workflow"], data["text"], data.get("chat", ""))


def _cancel(console: Console, data: Any) -> None:
    console.cancel(data["project"], data["run"])


_WORK = {
    "/api/answer": _answer,
    "/api/add": _add,
    "/api/remove": _remove,
    "/api/say": _say,
    "/api/cancel": _cancel,
}


class ConsoleServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let others share the port

    def __init__(self, console: Console, port: int = PORT) -> None:
        self.console = console
        self.secret = console.store.secret
        super().__init__(("127.0.0.1", port), _Handler)
        self.hosts = {f"{name}:{self.server_port}" for name in ("127.0.0.1", "localhost")}

    @property
    def url(self) -> str:
        # Browsers don't send what follows the #, so the secret isn't in any log.
        return f"http://127.0.0.1:{self.server_port}/#{self.secret}"


class _Handler(BaseHTTPRequestHandler):
    server: ConsoleServer
    timeout = 30

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path in _FILES and self._from_here():
            name, type_ = _FILES[url.path]
            self._send(files(__package__).joinpath("page", name).read_bytes(), type_)
        elif self._allowed():
            query = {name: values[0] for name, values in parse_qs(url.query).items()}
            if url.path == "/api/overview":
                self._reply(lambda console: console.overview())
            elif url.path == "/api/runs":
                self._reply(
                    lambda console: console.runs(
                        min(max(int(query.get("limit", "50")), 1), 1000),
                        project=query.get("project", ""),
                        search=query.get("search", ""),
                        state=query.get("state", ""),
                        day=query.get("day", ""),
                    )
                )
            elif url.path == "/api/trace":
                self._reply(lambda console: console.trace(query["project"], query["id"]))
            elif url.path == "/api/dashboard":
                self._reply(
                    lambda console: console.dashboard(
                        int(query.get("days", "7")), project=query.get("project", "")
                    )
                )
            elif url.path == "/api/run":
                self._reply(lambda console: console.run(query["project"], query["id"]))
            elif url.path == "/api/workflows":
                self._reply(lambda console: console.workflows())
            elif url.path == "/api/chat":
                self._reply(lambda console: console.chat(query.get("id", "")))
            elif url.path == "/api/folders":
                self._reply(lambda console: console.look(query.get("path", "")))
            elif url.path == "/api/answers":
                self._reply(lambda console: console.answers())
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "there is no such page")

    def do_POST(self) -> None:
        if self.path in _RECEIVED:
            self._receive()
            return
        if not self._allowed():
            return
        length = self.headers.get("Content-Length", "")
        work = _WORK.get(self.path)
        if not work or not length.isdigit() or int(length) > _LARGEST:
            self._send_error(HTTPStatus.BAD_REQUEST, "this request can't be used")
            return
        body = self.rfile.read(int(length))
        self._reply(lambda console: work(console, json.loads(body)) or {})

    def _receive(self) -> None:
        """OpenTelemetry data. Any program on this computer may send it, but no website: a
        browser asks for permission to send this type of content, and doesn't get it."""
        if not self._from_here():
            return
        length = self.headers.get("Content-Length", "")
        if self.headers.get("Content-Type") != _PROTOBUF:
            self._send_error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, f"send it as {_PROTOBUF}")
            return
        if not length.isdigit() or int(length) > _LARGEST_TRACES:
            self._send_error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "this is too much at once")
            return
        body = self.rfile.read(int(length))
        try:
            if self.headers.get("Content-Encoding") in ("gzip", "deflate"):
                unzip = zlib.decompressobj(wbits=47)  # tells the two apart by itself
                body = unzip.decompress(body, _LARGEST_TRACES)
                if unzip.unconsumed_tail:
                    raise ValueError("this is too much at once")
            if self.path == "/v1/traces":
                self.server.console.telemetry.add_traces(body)
            elif self.path == "/v1/logs":
                self.server.console.telemetry.add_logs(body)
        except (AgentCruxError, ValueError, zlib.error) as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except sqlite3.Error as exc:  # the program tries this one again
            self._send_error(HTTPStatus.SERVICE_UNAVAILABLE, str(exc))
        else:
            self._send(b"", _PROTOBUF)

    def _from_here(self) -> bool:
        # Another website could point its own name at this computer.
        if self.headers.get("Host") in self.server.hosts:
            return True
        self._send_error(HTTPStatus.FORBIDDEN, "use the address that agentcrux-console printed")
        return False

    def _allowed(self) -> bool:
        if not self._from_here():
            return False
        given = self.headers.get("X-Agentcrux-Secret", "")
        if secrets.compare_digest(given.encode(), self.server.secret.encode()):
            return True
        self._send_error(HTTPStatus.FORBIDDEN, "open the address that agentcrux-console printed")
        return False

    def _reply(self, work: Any) -> None:
        try:
            found = work(self.server.console)
        except (AgentCruxError, KeyError, TypeError, ValueError) as exc:
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
        except Exception as exc:  # such as a database that can't be read just now
            self._send_error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")
        else:
            if found is None:
                self._send_error(HTTPStatus.NOT_FOUND, "there is no such run")
            else:
                self._send(json.dumps(found, default=str).encode(), "application/json")

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        self._send(json.dumps({"error": message}).encode(), "application/json", status)

    def _send(self, body: bytes, type_: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", type_ if type_ == _PROTOBUF else f"{type_}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in _HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass
