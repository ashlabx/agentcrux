"""What the agent can do, for a shop that only exists here."""

import os

from agentcrux import tool


@tool(repeatable=True)  # looking twice does no harm
def find_payment(order: int) -> str:
    """Look up a payment."""
    return "19.90, paid by card"


@tool
def refund(order: int, amount: float) -> str:
    """Refund an order."""
    print(f"Refunding {amount} for order {order}", flush=True)
    if os.environ.get("CRASH"):
        os._exit(1)  # the refund is paid, but the program never gets to say so
    return "Refunded"
