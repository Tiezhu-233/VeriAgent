"""Audit causal requirements without imposing one specific search order."""


def audit_trajectory(result, events, required=(), forbidden=()):
    issues = []
    visible = {}
    tools = set()
    stopped = False
    for i, e in enumerate(events, 1):
        if e["step"] != i or e["run_id"] != result["run_id"]:
            issues.append("bad_sequence")
        if any(v < 0 for v in e["budget_left"].values()):
            issues.append("over_budget")
        if stopped:
            issues.append("event_after_stop")
        if e["event_type"] == "model" and e["outcome"] == "ok":
            visible[e["call_id"]] = set(e["evidence_ids"])
        if e["event_type"] == "tool":
            tools.add(e["tool"])
        if e["event_type"] == "finalize":
            stopped = True
            for c in result.get("citations", []):
                if c["evidence_id"] not in visible.get(c["call_id"], set()):
                    issues.append("invisible_citation")
    if not stopped:
        issues.append("no_final_event")
    if result["status"] == "resolved" and not result.get("citations"):
        issues.append("missing_citations")
    if set(required) - tools:
        issues.append("missing_action")
    if set(forbidden) & tools:
        issues.append("forbidden_action")
    return issues
