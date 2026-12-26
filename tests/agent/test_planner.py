from src.agent.contracts import RequestEvidence
from src.agent.planner import plan, replan
from src.agent.state import RunState
from src.data.records import ClaimInput
from src.utils.config_loader import load_settings


def test_date_gap_only():
    s = RunState(
        ClaimInput("c", "Opening"), load_settings(overrides={"agent": {"planner_enabled": True}})
    )
    plan(s)
    assert not s.pending and not s.budget.used["model_calls"]
    req = RequestEvidence(missing_fact="exact date")
    q = replan(s, req)
    assert q == "Opening publication date"
    s.queries.add(q.lower())
    assert replan(s, req) is None
