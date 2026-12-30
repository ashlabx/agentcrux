"""Letting other programs start workflows."""

import inspect
import time
from collections.abc import Callable
from typing import Any

from dbos import DBOS

from ..errors import ConfigError

OFFER = "agentcrux.offer"
"""The workflow that leaves on record what offer() offers, and the queue for what is sent."""


def offer(*workflows: Callable[..., Any]) -> list[dict[str, Any]]:
    """Let other programs start these workflows with a message, through the same database.

    Call it after DBOS.launch(), in a program that keeps running, such as a web server. A
    script can use serve() instead. A workflow gets the message as its first argument, and
    what it returns is the reply. If it has a `history` parameter, that gets the earlier
    messages of the chat, as a list of Message.

    Another program finds what is offered in the last workflow called OFFER, and puts a
    message in the queue of that name. Returns the offers: `name`, `about` and `history`.
    """
    offers = []
    for workflow in workflows:
        name = getattr(workflow, "dbos_function_name", None)
        if name is None:
            raise ConfigError(f"{workflow!r} isn't a DBOS workflow")
        signature = inspect.signature(workflow)
        try:
            signature.bind("text")
        except TypeError as exc:
            raise ConfigError(f"{name} must work with one argument, the message: {exc}") from exc
        about = (inspect.getdoc(workflow) or "").split("\n")[0]
        offers.append({"name": name, "about": about, "history": "history" in signature.parameters})
    DBOS.register_queue(OFFER, on_conflict="always_update")
    last = DBOS.list_workflows(name=OFFER, status="SUCCESS", sort_desc=True, limit=1)
    if not last or last[0].output != offers:
        # Registered here and not on import. That would change the version that DBOS works out
        # for every program, and runs of the old version aren't continued.
        record = DBOS.workflow(name=OFFER)(_offer)
        DBOS.start_workflow(record, offers).get_result()
    return offers


def serve(*workflows: Callable[..., Any]) -> None:
    """offer() these workflows, and keep the program running until Ctrl-C."""
    offer(*workflows)
    names = ", ".join(workflow.dbos_function_name for workflow in workflows)  # type: ignore[attr-defined]
    print(
        f"Ready to run {names} for other programs. Press Ctrl-C to stop.",
        flush=True,
    )
    try:
        # Not one endless wait: a Ctrl-C that arrives in another thread wouldn't end it.
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping.", flush=True)


def _offer(offers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return offers
