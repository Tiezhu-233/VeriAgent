import re

from .contracts import RequestEvidence
from .evidence import normalize


def plan(state):
    if state.agent["planner_enabled"]:
        parts = re.split(r"\s+(?:and|but)\s+(?=[A-Z])|[；;]", state.case.text)
        if 1 < len(parts) <= 4:
            state.pending = {f"part{i + 1}": v.strip() for i, v in enumerate(parts)}
    state.events.emit("plan", subclaims=list(state.pending), phase="PLAN")


def replan(state, request: RequestEvidence):
    state.phase = "REPLAN"
    state.focus = request.subclaim_id
    state.gaps = [request.missing_fact]
    reason = (
        "missing_date"
        if re.search(r"date|when|time|日期|时间", request.missing_fact, re.I)
        else "missing_fact"
    )
    state.events.emit("replan", outcome=reason, subclaim_id=state.focus)
    fresh = [q for q in request.queries if normalize(q).casefold() not in state.queries]
    if fresh:
        return fresh[0]
    if not state.agent["planner_enabled"]:
        return None
    query = (
        state.pending.get(state.focus, state.case.text)
        + " "
        + ("publication date" if reason == "missing_date" else request.missing_fact)
    )
    return query if normalize(query).casefold() not in state.queries else None
