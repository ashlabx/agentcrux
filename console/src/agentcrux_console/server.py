"""The web server of the console.

An answer can release a payment, so only the person who started it may give one. It
listens on this computer only, and every request for data needs a secret that is in the
address it prints. So neither other users of the computer nor other websites get in.
"""

import json
import os
import secrets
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
PORT = 4318
"""Where programs send OpenTelemetry data unless told otherwise."""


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
                    )
                )
            elif url.path == "/api/run":
                self._reply(lambda console: console.run(query["project"], query["id"]))
            elif url.path == "/api/answers":
                self._reply(lambda console: console.answers())
            else:
                self._send_error(HTTPStatus.NOT_FOUND, "there is no such page")

    def do_POST(self) -> None:
        if not self._allowed():
            return
        length = self.headers.get("Content-Length", "")
        if self.path != "/api/answer" or not length.isdigit() or int(length) > _LARGEST:
            self._send_error(HTTPStatus.BAD_REQUEST, "this request can't be used")
            return
        body = self.rfile.read(int(length))

        def answer(console: Console) -> dict[str, Any]:
            data = json.loads(body)
            console.answer(
                data["project"], data["workflow_id"], data["question_id"], data["answer"]
            )
            return {}

        self._reply(answer)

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
        self.send_header("Content-Type", f"{type_}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in _HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass
