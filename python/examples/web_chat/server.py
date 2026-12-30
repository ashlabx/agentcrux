"""A web page that shows an agent's answer while it is written, with server-sent events (SSE).

    pip install "agentcrux[openai,dbos]" starlette uvicorn
    python server.py

Then open http://127.0.0.1:8000. It has no sign-in, so it is for this computer only.
"""

import json
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.responses import HTMLResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from agentcrux.app import App
from agentcrux.workflows import DBOS, arun_events

PAGE = """<!doctype html>
<meta charset="utf-8">
<title>Support</title>
<form><input name="text" size="60" value="What is order 42?"> <button>Send</button></form>
<pre style="white-space: pre-wrap"></pre>
<script>
const form = document.querySelector("form"), out = document.querySelector("pre")
form.onsubmit = async submitted => {
  submitted.preventDefault()
  const body = JSON.stringify({text: form.text.value})
  const headers = {"Content-Type": "application/json"}
  const {id} = await (await fetch("/runs", {method: "POST", headers, body})).json()
  const events = new EventSource("/runs/" + encodeURIComponent(id))
  events.onopen = () => out.textContent = ""  // it starts again after a lost connection
  events.onmessage = message => {
    const event = JSON.parse(message.data)
    if (event.type == "text") out.textContent += event.text
    if (event.type == "discard") out.textContent = out.textContent.slice(0, -event.text.length)
    if (event.type == "tool_start") out.textContent += "[" + event.tool + "]\\n"
    if (event.type == "failed") out.textContent += "\\nSomething went wrong."
    if (event.type == "done" || event.type == "failed") events.close()
  }
}
</script>
"""


def make_server(app: App) -> Starlette:
    async def start(request):
        # A page of another site can't send this type without permission, which it doesn't get.
        if request.headers.get("content-type") != "application/json":
            return JSONResponse({"error": "send JSON"}, status_code=415)
        text = (await request.json())["text"]
        # In a thread, as agents aren't async.
        run = await run_in_threadpool(DBOS.start_workflow, app.agents.support.workflow, text)
        return JSONResponse({"id": run.workflow_id})

    async def follow(request):
        id = request.path_params["id"]

        async def lines():
            async for event in arun_events(id):
                tool = event.call.name if event.call else None
                yield line(type=event.type, text=event.text, tool=tool)
            status = await DBOS.get_workflow_status_async(id)
            yield line(type="done" if status.status == "SUCCESS" else "failed")

        return StreamingResponse(lines(), media_type="text/event-stream")

    return Starlette(
        routes=[
            Route("/", lambda request: HTMLResponse(PAGE)),
            Route("/runs", start, methods=["POST"]),
            Route("/runs/{id}", follow),
        ],
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])],
    )


def line(**data) -> str:
    return f"data: {json.dumps(data)}\n\n"


if __name__ == "__main__":
    with App.from_config(Path(__file__).with_name("agentcrux.toml")) as app:
        uvicorn.run(make_server(app), host="127.0.0.1", port=8000)
