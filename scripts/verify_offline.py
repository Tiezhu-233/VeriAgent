"""Validate offline artifacts and fail CI without printing detected secret values."""

import json
import re
import sys

from src.agent import FactCheckAgent
from src.agent.evidence import normalize
from src.data.loaders import load_records
from src.data.manifest import fingerprint
from src.evaluation.evidence import audit_evidence
from src.evaluation.trajectory import audit_trajectory
from src.retrieval import RetrievalPipeline
from src.utils.config_loader import ROOT, load_settings


def verify(folder):
    cfg = load_settings(ROOT / "config/profiles/replay.yaml")
    assert FactCheckAgent and RetrievalPipeline and cfg["profile"] == "replay"
    cases = {r.claim.claim_id: r.claim for r in load_records(cfg["paths"]["input_dataset"])}
    responses = json.loads((ROOT / cfg["retrieval"]["snapshots"]).read_text(encoding="utf8"))
    for path in (ROOT / "config").rglob("*.yaml"):
        for line in path.read_text(encoding="utf8").splitlines():
            if re.search(r"^\s*(?:api_key|cx|secret|access_token):", line) and not re.search(
                r"\$\{[A-Z_0-9]+\}", line
            ):
                raise ValueError(f"non-environment credential field in {path}")
    for directory in (ROOT / "src", ROOT / "config", folder):
        for path in directory.rglob("*"):
            if (
                path.suffix in (".py", ".yaml", ".log", ".jsonl", ".json")
                and "query_gen" not in path.parts
            ):
                if re.search(r"(?:tvly-|sk-|hf_)[\w-]{20,}", path.read_text(encoding="utf8")):
                    raise ValueError(f"possible credential in {path}")
    seen = set()
    for line in (folder / "results.jsonl").read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        key = r["claim_id"]
        if key in seen or key not in cases:
            raise ValueError(f"Unexpected or duplicate replay case: {key}")
        seen.add(key)
        events = [
            json.loads(e) for e in (folder / r["trace_ref"]).read_text(encoding="utf8").splitlines()
        ]
        issues = audit_trajectory(r, events, required=["web_search"])
        pages = responses[key].get("fetch", {})
        snapshots = {
            fingerprint(body): body
            for p in pages.values()
            if (body := normalize(p.get("text", "")))
        }
        audit = audit_evidence(r, snapshots, cases[key].as_of)
        for citation, check in zip(r["citations"], audit["citations"], strict=True):
            page = pages.get(citation["url"], {})
            if (
                not check["span"]
                or not check["time"]
                or page.get("published_at") != citation["published_at"]
                or fingerprint(normalize(page.get("text", ""))) != citation["snapshot_id"]
            ):
                issues.append("citation_snapshot_mismatch")
        if any(r["usage"][key] for key in ("search_attempts", "fetch_attempts")):
            issues.append("external_attempt_in_replay")
        if issues:
            raise ValueError(f"{r['claim_id']}: {issues}")
    if seen != cases.keys():
        raise ValueError("Incomplete replay")
    assert "torch" not in sys.modules and "transformers" not in sys.modules
    print("Offline checks passed")


if __name__ == "__main__":
    verify(ROOT / "runs/demo")
