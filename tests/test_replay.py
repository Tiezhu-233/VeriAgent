from dataclasses import replace
from pathlib import Path

import pytest

from src.data.loaders import load_records
from src.services.checks import build_dependencies, run_check
from src.storage.run_store import RunStore
from src.utils.config_loader import load_settings


def test_replay_and_miss(tmp_path):
    deps = build_dependencies(load_settings("config/profiles/replay.yaml"))
    a, b = [r.claim for r in load_records("tests/fixtures/cases.jsonl")]
    x, y = [run_check(a, deps) for _ in range(2)]
    assert x.status == y.status == "resolved" and x.citations == y.citations
    assert [(e["event_type"], e["evidence_ids"]) for e in x.events] == [
        (e["event_type"], e["evidence_ids"]) for e in y.events
    ]
    assert run_check(b, deps).verdict == "Unverifiable"
    assert run_check(replace(a, claim_id="timeout"), deps).stop_reason == "provider_timeout"
    deps.replay.data["archive"]["fetch"].clear()
    assert run_check(a, deps).stop_reason == "replay_miss"


def test_resume(tmp_path):
    deps = build_dependencies(load_settings("config/profiles/replay.yaml"))
    base = load_records("tests/fixtures/cases.jsonl")[1].claim
    cases = [replace(base, claim_id=str(i)) for i in range(6)]
    for case in cases:
        deps.replay.data[case.claim_id] = deps.replay.data["missing"]
    path = tmp_path / "results.jsonl"
    first = RunStore(path, deps.cfg, cases)
    for case in cases[:5]:
        first.record(case, deps)
    second = RunStore(path, deps.cfg, cases, resume=True)
    for case in cases:
        second.record(case, deps)
    assert len(list(tmp_path.glob("traces/*"))) == 6
    assert len(path.read_text().splitlines()) == 6


def test_resume_rejects_updated_image_at_the_same_path(tmp_path):
    cfg = load_settings("config/profiles/vision.yaml")
    case = load_records(cfg["paths"]["input_dataset"])[0].claim
    image = tmp_path / "photo.png"
    image.write_bytes(Path(case.image_refs[0]).read_bytes())
    cases = [replace(case, image_refs=(str(image),))]
    path = tmp_path / "results.jsonl"
    RunStore(path, cfg, cases)
    # Interruption after writing the manifest but before the first result.
    assert not RunStore(path, cfg, cases, resume=True).results
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="manifest mismatch"):
        RunStore(path, cfg, cases, resume=True)
