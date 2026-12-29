from agentcrux.app import App, run_once

app = App.from_config()


@app.step
def in_stock(order: int) -> bool:
    return False


@run_once
def tell_customer(text: str) -> None:
    print("Email:", text, flush=True)


@app.workflow
def handle_return(order: str) -> str:
    """Send the number of an order that came back, such as: 42."""
    if in_stock(int(order)):
        return "Sent a new one"
    text = app.agents.refund_agent(f"Refund order {order}")
    tell_customer(text)
    return text
