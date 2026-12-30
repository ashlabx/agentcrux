import json
import logging
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


class FakeServer:
    """Answers HTTP requests from a queue, and keeps what it was sent."""

    def __init__(self):
        self.replies = deque()
        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length", 0)))
                fake.requests.append((self.path, dict(self.headers), json.loads(body)))
                status, content_type, data, headers = fake.replies.popleft()
                if callable(data):
                    data = data(json.loads(body))
                self.send_response(status)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(data)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self._http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, args=(0.01,), daemon=True).start()

    def reply(self, status, content_type, data, **headers):
        """`data` may be a function of the request's JSON body."""
        self.replies.append((status, content_type, data, headers))

    @property
    def body(self):
        """The last request's JSON body."""
        return self.requests[-1][2]

    def close(self):
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def server():
    fake = FakeServer()
    yield fake
    fake.close()


@pytest.fixture(autouse=True)
def fresh_dbos_log():
    """DBOS keeps writing to the output that it finds first, which may be a test's own."""
    yield
    logging.getLogger("dbos").handlers.clear()
