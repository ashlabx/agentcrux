import time

from agentcrux import tool


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return f"Order {order}: a lamp for 19.90 dollars, delivered yesterday"


def refund(order: int, amount: float) -> str:
    """Pay money back for an order."""
    print("Paying...")
    time.sleep(10)  # stands in for a slow payment
    return "Refunded"
