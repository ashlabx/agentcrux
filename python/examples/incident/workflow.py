"""What happens in an incident, and in which order. The agents are in agentcrux.toml."""

import tools
from pydantic import BaseModel

from agentcrux.app import App, run_once

app = App.from_config()
agents = app.agents


class Cause(BaseModel):
    cause: str
    evidence: str
    fix: str


class Diagnosis(BaseModel):
    causes: list[Cause]


class Verdict(BaseModel):
    holds: bool
    reason: str


class Review(BaseModel):
    good: bool
    comment: str


check_status = app.step(tools.check_status)


@run_once(needs_approval=True)
def publish(text: str) -> None:
    """Put a text on the public status page."""
    tools.publish(text)


@app.workflow
def handle_incident(report: str) -> str:
    """Report an outage, such as: Customers can't pay since about 14:00."""
    brief = agents.triage(report)
    findings = app.together(
        agents.log_analyst,
        agents.metrics_analyst,
        agents.change_analyst,
        agents.support_analyst,
        task=brief,
    )
    facts = "\n\n".join([f"Brief: {brief}", *findings])

    tried: list[str] = []
    for _ in range(4):
        fix = find_fix(facts, tried)
        if fix is None:
            continue
        done = agents.fixer(f"Cause: {fix.cause}\nFix: {fix.fix}")
        status = check_status()
        tried.append(f"{fix.fix}: {done} Afterwards: {status}")
        if status.startswith("OK"):
            break
    else:
        return "Not solved, a person must take over. Tried so far:\n" + "\n".join(tried)

    text = write_update(f"{facts}\n\nWhat was done:\n" + "\n".join(tried))
    publish(text)
    return f"Solved. The cause: {fix.cause}\n\nPublished:\n{text}"


def find_fix(facts: str, tried: list[str]) -> Cause | None:
    """The most likely cause that a skeptic can't disprove."""
    known = f"{facts}\n\nTried so far:\n" + ("\n".join(tried) or "nothing")
    causes = agents.lead(known, output=Diagnosis).causes
    questions = [f"{c.cause}\nEvidence: {c.evidence}\nProposed fix: {c.fix}" for c in causes]
    verdicts = app.each(agents.skeptic, questions, output=Verdict)
    for cause, verdict in zip(causes, verdicts, strict=True):
        if verdict.holds:
            return cause
        tried.append(f"Not {cause.cause}: {verdict.reason}")
    return None


def write_update(facts: str) -> str:
    text = comment = ""
    for _ in range(3):
        text = agents.writer(f"{facts}\n\nYour last text: {text}\nTo improve: {comment}")
        review = agents.reviewer(f"{facts}\n\nThe text:\n{text}", output=Review)
        if review.good:
            break
        comment = review.comment
    return text  # a person sees it before it is published


if __name__ == "__main__":
    app.serve()
