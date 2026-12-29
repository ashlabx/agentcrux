"""What the agents can do, for a shop that only exists here."""

from agentcrux import tool


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return "1 lamp, 39.90, paid by card, delivered yesterday"


@tool(repeatable=True)
def read_policy(topic: str) -> str:
    """Read the shop's rules about a topic."""
    return "Items that arrive broken are refunded in full within 30 days, without a return."


@tool(repeatable=True)
def find_claims(order: int) -> str:
    """Look up earlier claims by the customer who placed an order."""
    return "No earlier claims. Customer since 2021."


@tool
def refund(order: int, amount: float) -> str:
    """Pay money back to a customer."""
    print(f"Refunding {amount} for order {order}", flush=True)
    return f"Refunded {amount}. It arrives within 3 days."
