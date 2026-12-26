import json

import pytest

from src.data.loaders import load_records
from src.services.checks import build_dependencies, run_check
from src.utils.config_loader import load_settings


@pytest.mark.parametrize("mode", ["react_rag", "direct", "single_rag", "react"])
def test_parse_failures_distinct_from_abstentions(mode):
    cfg = load_settings("config/profiles/replay.yaml", {"agent": {"verdict_prompt_style": mode}})
    deps = build_dependencies(cfg)
    case = load_records("tests/fixtures/cases.jsonl")[1].claim
    deps.replay.data[case.claim_id]["model"] = ["unparseable", "still not valid"]
    ep = run_check(case, deps)
    assert ep.verdict is None and ep.status == "failed" and ep.stop_reason == "parse_error"


def test_late_fetch_requires_model_read():
    cfg = load_settings("config/profiles/replay.yaml", {"retrieval": {"auto_fetch": False}})
    deps = build_dependencies(cfg)
    case = load_records("tests/fixtures/cases.jsonl")[0].claim
    model = deps.replay.data["archive"]["model"]
    model.append(model[0])
    ep = run_check(case, deps)
    assert ep.verdict == "True" and ep.citations[0]["call_id"] == 2
    cfg["budget"]["max_model_calls"] = 1
    ep = run_check(case, deps)
    assert ep.status != "resolved" and ep.stop_reason == "budget_exhausted"
    assert not any(e["event_type"] == "fetch_attempts" for e in ep.events)


def test_ambiguous_images(tmp_path):
    from pathlib import Path

    path = tmp_path / "input.json"
    relative = "tests/fixtures/images/marker.png"
    path.write_text(json.dumps([{"id": "a", "claim": "x", "image": relative}]))
    copy = tmp_path / relative
    copy.parent.mkdir(parents=True)
    copy.write_bytes(Path(relative).read_bytes())
    with pytest.raises(ValueError, match="ambiguous"):
        load_records(path)
    assert load_records(path, root=tmp_path)[0].claim.image_refs == (str(copy),)


def test_replay_timeout_no_error_to_label():
    cfg = load_settings("config/profiles/replay.yaml")
    deps = build_dependencies(cfg)
    case = load_records("tests/fixtures/cases.jsonl")[0].claim
    deps.replay.data["archive"]["fetch"]["https://archive.example.org/history"] = {
        "error": "provider_timeout"
    }
    ep = run_check(case, deps)
    assert ep.status == "failed" and ep.stop_reason == "provider_timeout"
    assert not ep.usage["model_calls"] and ep.verdict is None
