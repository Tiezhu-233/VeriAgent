import pytest

from src.agent.budget import Stop
from src.agent.query_engine import QueryPlan
from src.agent.state import RunState
from src.data.records import ClaimInput
from src.retrieval.service import RetrievalService, search_engines
from src.utils.config_loader import load_settings


def state(attempts):
    return RunState(
        ClaimInput("test", "the public registry"),
        load_settings(overrides={"budget": {"max_search_attempts": attempts, "backoff_s": 0.001}}),
    )


def test_retry_and_fallback():
    s = state(3)
    seen = []

    def timeout(q, n, t):
        seen.append(q)
        raise TimeoutError()

    engines = {"a": timeout, "b": lambda q, n, t: []}
    assert search_engines(s, engines, "one", 1) == []
    assert s.budget.used["search_attempts"] == 3 and seen == ["one", "one"]
    with pytest.raises(Stop, match="budget_exhausted"):
        search_engines(s, engines, "extra", 1)
    assert len(seen) == 2


def test_expansion():
    s = state(2)
    calls = []
    service = RetrievalService(s.cfg, search_client=lambda q, n, t: calls.append(q) or [])
    with pytest.raises(Stop, match="budget_exhausted"):
        service.retrieve(QueryPlan(("q", "b", "q", "d"), "rules"), s)
    assert calls == ["q", "b"]
    assert s.budget.used["search_actions"] == 1 and s.budget.used["search_attempts"] == 2
