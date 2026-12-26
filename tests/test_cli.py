import json

import pytest

from evaluate_inference_results import main as score
from run_agent_fact_check import main
from scripts.verify_offline import verify
from src.data.manifest import fingerprint
from src.evaluation.evidence import audit_evidence
from src.evaluation.trajectory import audit_trajectory
from src.reasoning.inference import RAGInferencePipeline


def test_strict_end_to_end(tmp_path):
    path = tmp_path / "results.jsonl"
    args = ["--config", "config/profiles/replay.yaml", "--output", str(path)]
    assert main(args) == 0
    assert main(args + ["--resume"]) == 0
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert len(rows) == 2
    scored = ["--manifest", "tests/fixtures/manifest.json", "--results", str(path), "--strict"]
    assert score(scored) == 0
    assert score(["--results-dir", str(tmp_path), "--strict"]) == 0
    row = rows[0]
    trace = list(map(json.loads, (tmp_path / row["trace_ref"]).read_text().splitlines()))
    assert not audit_trajectory(row, trace)
    text = row["citations"][0]["quote"]
    assert audit_evidence(row, {fingerprint(text): text})["citations"][0]["span"]
    row["citations"][0]["call_id"] = 999
    assert "invisible_citation" in audit_trajectory(row, trace)
    path.write_text(json.dumps(rows[0]))
    assert score(scored) == 1


def test_unknown_cli_file(tmp_path):
    p = tmp_path / "empty"
    p.touch()
    with pytest.raises(ValueError, match="empty"):
        main(["--input", str(p), "--dry-run"])


def test_manifest_binds_the_selected_input_and_reference(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text('{"claim_id":"six","claim":"Local flood statistics"}\n')
    config = ["--config", "config/profiles/replay.yaml", "--input", str(source)]
    first = tmp_path / "unlabelled"
    assert main(config + ["--output", str(first / "results.jsonl")]) == 0
    assert "ground_truth" not in json.loads((first / "manifest.json").read_text())
    second = tmp_path / "labelled"
    args = config + [
        "--ground-truth",
        "tests/fixtures/six.jsonl",
        "--output",
        str(second / "results.jsonl"),
    ]
    assert main(args) == 0
    assert score(["--results-dir", str(second), "--strict"]) == 0
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        main(args + ["--resume"])


def test_cannot_overwrite_a_run_manifest(tmp_path):
    args = ["--config", "config/profiles/replay.yaml", "--output"]
    assert main(args + [str(tmp_path / "results.jsonl")]) == 0
    manifest = tmp_path / "manifest.json"
    saved = manifest.read_bytes()
    with pytest.raises(ValueError, match="reserved"):
        main(args + [str(manifest), "--resume"])
    with pytest.raises(ValueError, match="directory exists"):
        main(args + [str(tmp_path / "other.jsonl")])
    with pytest.raises(ValueError, match="manifest mismatch"):
        main(args + [str(tmp_path / "other.jsonl"), "--resume"])
    assert saved == manifest.read_bytes()


def test_rag_jsonl_redacts_sensitive_fields(tmp_path):
    dest = tmp_path / "results.jsonl"
    pipeline = RAGInferencePipeline(None, None, output_path=dest)
    pipeline.save_results(
        [
            {
                "claim_id": "task-123",
                "api_key": "secret-value",
                "url": "https://example.org/?token=private-value",
            }
        ]
    )
    text = dest.read_text()
    assert "secret-value" not in text and "private-value" not in text
    assert json.loads(text)["claim_id"] == "task-123"


def test_offline_audit_detects_tampered_quote(tmp_path):
    dest = tmp_path / "results.jsonl"
    assert main(["--config", "config/profiles/replay.yaml", "--output", str(dest)]) == 0
    records = [json.loads(line) for line in dest.read_text().splitlines()]
    records[0]["citations"][0]["quote"] = "The archive opened in 1980."
    dest.write_text("\n".join(map(json.dumps, records)))
    with pytest.raises(ValueError, match="archive: .*citation_snapshot_mismatch"):
        verify(tmp_path)
