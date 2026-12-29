from pydantic import BaseModel

from agentcrux.app import App, run_once

app = App.from_config()
agents = app.agents


class Review(BaseModel):
    good: bool
    comment: str


@run_once
def send_email(text: str) -> None:
    print(f"\nEmail:\n{text}\n", flush=True)


@app.workflow
def handle_complaint(complaint: str) -> str:
    """Send a complaint, such as: Order 42: the lamp arrived broken. Can I get my money back?"""
    team = (agents.order_agent, agents.policy_agent, agents.customer_agent)
    findings = "\n".join(app.together(*team, task=complaint))
    decision = agents.decision_agent(f"Complaint: {complaint}\n\nFindings:\n{findings}")

    facts = f"Complaint: {complaint}\n\nWhat was done: {decision}"
    comment = "-"
    for _ in range(3):
        draft = agents.writer(f"{facts}\n\nTo improve: {comment}")
        review = agents.reviewer(f"{facts}\n\nReply: {draft}", output=Review)
        if review.good:
            send_email(draft)
            return draft
        comment = review.comment
    raise RuntimeError("none of the replies passed the review")
