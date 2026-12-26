import pytest

from src.agent.agent import FactCheckAgent
from src.agent.contracts import VerdictCandidate
from src.agent.evidence import EvidenceStore
from src.agent.finalize import assess_candidate
from src.agent.tools import ToolExecutor


class Script:
    def chat(self, messages):
        return "True. Same answer."


@pytest.mark.parametrize("mode", ["direct", "react", "react_rag", "single_rag", "no_retrieval"])
def test_repeated_true_without_evidence(mode):
    tools = ToolExecutor({})
    tools.search_client = lambda q, n, t: []
    episode = FactCheckAgent(Script(), tools, max_turns=2, verdict_prompt_style=mode).run(
        "question"
    )
    assert episode.verdict in (None, "Unverifiable") and episode.status != "resolved"
    assert episode.raw_prediction == "True" and episode.usage["model_calls"] <= 2


def test_visible_evidence_allows_submit():
    store = EvidenceStore("x")
    e = store.add_passage("https://a.org/page", "Officials released the number 42.")
    candidate = VerdictCandidate(
        verdict="True",
        justification="why",
        citations=[{"evidence_id": e.evidence_id, "quote": "number 42"}],
    )
    assert not assess_candidate(candidate, store, 1).can_publish
    store.mark_shown(1, [e])
    assert assess_candidate(candidate, store, 1).can_publish
    assert not assess_candidate(candidate, store, 2).can_publish
    candidate.citations[0].quote = "not in this text"
    assert not assess_candidate(candidate, store, 1).can_publish
    assert not assess_candidate(candidate, EvidenceStore("other"), 1).can_publish
