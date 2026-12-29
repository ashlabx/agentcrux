"""A small simulated shop that is really broken. Only the right fix repairs it.

Its state is in shop.json, next to this file. Delete that to break the shop again.
"""

import json
from pathlib import Path

from agentcrux import tool

STATE = Path(__file__).with_name("shop.json")
BROKEN = {"payments.db_connections": 5, "checkout.version": "v212", "status_page": []}

SERVICES = {
    "web": "The shop's pages. Uses checkout and search.",
    "checkout": "Takes orders. Uses payments.",
    "payments": "Charges cards. Has a database of its own.",
    "search": "Finds products.",
}
CHANGES = {
    "C-116": "11:30 search: rebuild the index every day from 11:30 to 15:30.",
    "C-117": "14:01 checkout: release v212, was v211. New text on the order button. No other code.",
    "C-118": "14:02 payments: setting db_connections from 50 to 5, 'to save database costs'.",
}
LOGS = [
    "13:58 checkout INFO order 8101 placed",
    "14:01 checkout INFO v212 started",
    "14:02 payments INFO settings reloaded",
    "14:03 payments WARN waiting for a database connection, all 5 are in use",
    "14:04 payments ERROR no database connection within 30 s, charge 9134 dropped",
    "14:04 checkout ERROR payments didn't answer within 30 s, order 8102 failed",
    "14:05 web WARN checkout answered with status 502",
    "14:05 search INFO index rebuild at 61%",
    "14:06 payments ERROR no database connection within 30 s, charge 9135 dropped",
]


def _state() -> dict:
    return json.loads(STATE.read_text("utf-8")) if STATE.exists() else dict(BROKEN)


def _set(**changes) -> None:
    STATE.write_text(json.dumps({**_state(), **changes}, indent=2), "utf-8")


def _works() -> bool:
    return int(_state()["payments.db_connections"]) >= 40


@tool(repeatable=True)
def list_services() -> dict:
    """List the shop's services, and what each depends on."""
    return SERVICES


@tool(repeatable=True)
def check_status() -> str:
    """Check whether customers can pay right now."""
    return "OK: 99.8% of payments work" if _works() else "DOWN: 88% of payments fail since 14:03"


@tool(repeatable=True)
def search_logs(service: str, text: str = "") -> list[str]:
    """Search the logs from 13:55 to 14:10.

    Args:
        service: The service's name.
        text: Only lines that contain this. Empty for all.
    """
    return [line for line in LOGS if f" {service} " in line and text.lower() in line.lower()]


@tool(repeatable=True)
def get_metrics(service: str) -> dict:
    """Get a service's metrics now, and what is usual."""
    works = _works()
    found = {
        "web": {"errors": "0.1%" if works else "31% since 14:04, usually 0.1%", "cpu": "35%"},
        "checkout": {"errors": "0.2%" if works else "88% since 14:03, usually 0.2%", "cpu": "20%"},
        "payments": {
            "cpu": "9%, usually 30%" if not works else "30%",
            "database connections in use": "31 of 50" if works else "5 of 5 since 14:02",
            "waiting for a connection": "0" if works else "140, usually 0",
        },
        "search": {"cpu": "95% since 11:30, usually 40%", "errors": "0.0%"},
    }
    return found.get(service, {"error": f"no such service, only: {', '.join(found)}"})


@tool(repeatable=True)
def list_changes() -> dict:
    """List today's changes, with their times and services."""
    return {id: text.split(": ")[0] for id, text in CHANGES.items()}


@tool(repeatable=True)
def read_change(id: str) -> str:
    """Read what a change does, such as C-116."""
    return CHANGES.get(id, "no such change")


@tool(repeatable=True)
def read_tickets() -> list[str]:
    """Read what customers wrote to support since 14:00."""
    return [
        "14:06 My card isn't accepted, it loads for half a minute and then says error.",
        "14:08 I can put things in my cart but not pay.",
        "14:09 Was I charged? The order isn't in my account.",
    ]


@tool(repeatable=True)
def count_failed_orders() -> dict:
    """Count orders since 14:00."""
    return {"failed": 412, "placed": 56, "cards charged without an order": 0}


@tool(repeatable=True)
def find_runbook(service: str) -> str:
    """Find the instructions for repairing a service."""
    return {
        "checkout": "A bad release: roll_back. It takes effect at once.",
        "payments": "It reads settings again when they change, so it needs no restart. "
        "Undo a bad setting with change_setting and the earlier value.",
    }.get(service, "No runbook. Change as little as possible.")


@tool
def roll_back(service: str, version: str) -> str:
    """Go back to an earlier version of a service."""
    _set(**{f"{service}.version": version})
    return f"{service} runs {version}"


@tool
def change_setting(service: str, setting: str, value: int) -> str:
    """Change a setting of a service."""
    _set(**{f"{service}.{setting}": value})
    return f"{service}.{setting} is {value}"


@tool
def restart(service: str) -> str:
    """Restart a service. Customers may see errors for a minute."""
    return f"{service} restarted"


def publish(text: str) -> None:
    _set(status_page=[*_state()["status_page"], text])
