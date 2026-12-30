from agentcrux import ToolBlocked, tool

ORDERS = {
    42: "a lamp for 19.90 dollars, delivered yesterday",
    43: "a clock for 25 dollars, delivered on Monday this week",
    44: "a chandelier for 900 dollars, delivered yesterday",
}


@tool(repeatable=True)  # looking twice does no harm
def find_order(order: int) -> str:
    """Look up an order."""
    return f"Order {order}: {ORDERS.get(order, 'not found')}"


def refund(order: int, amount: float) -> str:
    """Pay money back for an order."""
    return "Refunded"


def check_call(call):
    if call.name == "refund" and call.arguments["amount"] > 500:
        raise ToolBlocked("More than 500 dollars must be paid by hand")
