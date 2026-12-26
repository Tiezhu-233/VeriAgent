import json

import pytest

from src.data.loaders import DEFAULT_INPUT, load_records
from src.evaluation.adapters import ground_truth, load_results
from src.evaluation.metrics import evaluate_with_ground_truth


@pytest.mark.parametrize("style", ["rag", "agent", "v2"])
def test_unknown_label_roundtrip(tmp_path, style):
    truth = ground_truth(load_records(DEFAULT_INPUT))
    assert len(truth) == 138
    assert sum(t["label"] == "Unverifiable" for t in truth.values()) == 21
    rows = [
        {
            "claim_id": key,
            "prediction" if style == "rag" else "verdict": "UNKNOWN"
            if item["label"] == "Unverifiable"
            else item["label"],
        }
        for key, item in truth.items()
    ]
    if style == "v2":
        for row in rows:
            unknown = row["verdict"] == "UNKNOWN"
            row.update(
                schema_version="2.0",
                status="insufficient_evidence" if unknown else "resolved",
                missing_facts=["synthetic gap"] if unknown else [],
                citations=[]
                if unknown
                else [{"evidence_id": "synthetic", "quote": "scoring fixture"}],
            )
    path = tmp_path / "result"
    path.write_text(
        "\n".join(map(json.dumps, rows))
        if style == "v2"
        else json.dumps({"summary": {}, "results": rows} if style == "agent" else rows)
    )
    predictions = load_results(path)
    result = evaluate_with_ground_truth(predictions, truth)
    assert result["correct"] == result["matched"] == 138 and result["unmatched"] == 0
    assert result["accuracy"] == 1
    predictions[0]["verdict"] = "False"
    assert evaluate_with_ground_truth(predictions, truth)["correct"] == 137
    assert not evaluate_with_ground_truth(predictions[:-1], truth)["complete"]
    assert not evaluate_with_ground_truth(predictions + [predictions[0]], truth)["complete"]
    for bad in ("", "invalid", "probably true", None):
        for p in predictions:
            if truth[p["claim_id"]]["label"] == "Unverifiable":
                p["verdict"] = bad
        assert evaluate_with_ground_truth(predictions, truth)["correct"] == 116


def test_nested_agent_results(tmp_path):
    path = tmp_path / "agent.json"
    path.write_text(
        json.dumps({"summary": {}, "results": [{"claim_id": "one", "verdict": "True"}]})
    )
    assert (
        evaluate_with_ground_truth(load_results(path), {"one": {"label": "True"}})["matched"] == 1
    )
    path.write_text('{"summary":{}}')
    with pytest.raises(ValueError):
        load_results(path)
