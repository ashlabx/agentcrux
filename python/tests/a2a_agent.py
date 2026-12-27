"""A remote agent for the tests, made with the official A2A package."""

import asyncio
import socket
import threading
import time

import uvicorn
from a2a.helpers import (
    get_message_text,
    new_task_from_user_message,
    new_text_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes, create_rest_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    Part,
    TaskState,
)
from google.protobuf.json_format import ParseDict
from google.protobuf.struct_pb2 import Value
from starlette.applications import Starlette
from starlette.responses import RedirectResponse, Response


class Agent(AgentExecutor):
    """Does what the task's first word says."""

    def __init__(self):
        self.tasks = []
        self.stopped = []

    async def execute(self, context, events):
        text = get_message_text(context.message)
        self.tasks.append(text)
        if text == "chat":
            await events.enqueue_event(new_text_message("Just a message"))
            return
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(context.message)
            await events.enqueue_event(task)
        update = TaskUpdater(event_queue=events, task_id=task.id, context_id=task.context_id)

        async def end(state, words=None):
            message = new_text_message(words) if words else None
            await update.update_status(state=state, message=message)

        word, _, rest = text.partition(" ")
        if word == "slow":
            await end(TaskState.TASK_STATE_WORKING, "Working")
            await asyncio.sleep(float(rest))
            await update.add_artifact(parts=[new_text_part("Finally")])
            await end(TaskState.TASK_STATE_COMPLETED)
        elif word == "ask":
            await end(TaskState.TASK_STATE_INPUT_REQUIRED, "Which city?")
        elif word == "refuse":
            await end(TaskState.TASK_STATE_REJECTED, "Not my job")
        elif word == "fail":
            await end(TaskState.TASK_STATE_FAILED)
        elif word == "login":
            await end(TaskState.TASK_STATE_AUTH_REQUIRED, "Who are you?")
        elif word == "quiet":
            await end(TaskState.TASK_STATE_COMPLETED)
        elif word == "files":
            data = ParseDict({"price": 90}, Value())
            await update.add_artifact(
                parts=[
                    Part(data=data),
                    Part(url="https://example.com/a.pdf", filename="a.pdf"),
                    Part(raw=b"x", media_type="image/png"),
                ]
            )
            await end(TaskState.TASK_STATE_COMPLETED)
        else:
            await update.add_artifact(parts=[new_text_part(f"Echo: {text}")])
            await end(TaskState.TASK_STATE_COMPLETED)

    async def cancel(self, context, events):
        task = context.current_task
        self.stopped.append(task.id)
        update = TaskUpdater(event_queue=events, task_id=task.id, context_id=task.context_id)
        await update.update_status(state=TaskState.TASK_STATE_CANCELED)


class Server:
    """Serves the agent in a thread. `requests` has the path and headers of each request."""

    def __init__(self, *, binding="JSONRPC", version="1.0", interface_url=None):
        self.requests = []
        self.statuses = []  # given instead of the next answers
        self.agent = Agent()
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        card = AgentCard(
            name="Echo Agent!",
            description="Repeats things.",
            version="1",
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain"],
            capabilities=AgentCapabilities(streaming=True),
            supported_interfaces=[
                AgentInterface(
                    protocol_binding=binding,
                    protocol_version=version,
                    url=interface_url or self.url,
                )
            ],
            skills=[AgentSkill(id="echo", name="Echo", description="Says it back.", tags=["x"])],
        )
        handler = DefaultRequestHandler(
            agent_executor=self.agent, task_store=InMemoryTaskStore(), agent_card=card
        )
        app = Starlette(
            routes=[
                *create_agent_card_routes(card),
                *create_jsonrpc_routes(handler, "/", enable_v0_3_compat=True),
                *create_rest_routes(handler),
            ]
        )

        async def recording(scope, receive, send):
            if scope["type"] == "http":
                headers = {k.decode(): v.decode() for k, v in scope["headers"]}
                self.requests.append((scope["path"], headers))
                if self.statuses and (status := self.statuses.pop(0)):
                    if status == 302:
                        response = RedirectResponse("http://elsewhere.example/x?key=1", 302)
                    else:
                        response = Response(status_code=status)
                    await response(scope, receive, send)
                    return
            await app(scope, receive, send)

        config = uvicorn.Config(recording, port=port, log_level="critical", lifespan="off")
        self._server = uvicorn.Server(config)
        self._thread = threading.Thread(target=self._server.run, daemon=True)

    def __enter__(self):
        self._thread.start()
        while not self._server.started:
            time.sleep(0.01)
        return self

    def __exit__(self, *exc_info):
        self._server.should_exit = True
        self._server.force_exit = True
        self._thread.join(10)
