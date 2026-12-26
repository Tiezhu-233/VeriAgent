import pytest

from src.agent.evidence import EvidenceStore
from src.data.records import ClaimInput
from src.services.checks import build_dependencies, run_check
from src.utils.config_loader import load_settings


@pytest.mark.parametrize("relevant", [True, False])
def test_sixth_not_recency(relevant):
    store = EvidenceStore("test")
    for i in range(5):
        store.add_passage(f"https://local{i}.test/", f"Flood statistics number {i}")
    last = store.add_passage(
        "https://gov.uk/report",
        "Flood statistics wrong" if relevant else "unrelated",
        stance="refute",
    )
    selected = store.select_for_context("Flood statistics", 5)
    assert (last in selected) == relevant


@pytest.mark.parametrize("mode", ["react_rag", "direct"])
def test_second_pass_reads_sixth(mode):
    cfg = load_settings("config/profiles/replay.yaml", {"agent": {"verdict_prompt_style": mode}})
    deps = build_dependencies(cfg)
    case = ClaimInput("six", "Local flood statistics")
    data = deps.replay.data["six"]
    ep = run_check(case, deps)
    assert ep.status == "resolved" and ep.verdict == "False", ep.stop_reason
    assert ep.usage["model_calls"] == 2 and ep.usage["search_actions"] == 2
    assert ep.citations[0]["quote"] in data["fetch"]["https://records.example.org/report"]["text"]
    calls = [e for e in ep.events if e["event_type"] == "model"]
    assert ep.citations[0]["evidence_id"] not in calls[0]["evidence_ids"]
    assert ep.citations[0]["evidence_id"] in calls[1]["evidence_ids"]
