"""Print sanitized synthetic cases or refresh the static demo fixture."""

import argparse
import json

from src.data.loaders import ROOT, load_records
from src.services.checks import build_dependencies, run_check
from src.utils.config_loader import load_settings


def examples():
    base = ROOT / "tests/fixtures"
    for profile, path in [
        ("replay", "cases"),
        ("replay", "failure"),
        ("replay", "six"),
        ("vision", "vision"),
    ]:
        cfg = load_settings(ROOT / f"config/profiles/{profile}.yaml")
        deps = build_dependencies(cfg)
        for record in load_records(base / (path + ".jsonl")):
            case = record.claim
            e = run_check(case, deps)
            steps = [
                {
                    "event": v["event_type"],
                    "tool": v["tool"],
                    "outcome": v["outcome"],
                    "ms": v["duration_ms"],
                }
                for v in e.events
                if v["event_type"]
                in ("search_attempts", "fetch_attempts", "model", "replan", "vision")
            ]
            yield {
                "id": case.claim_id,
                "claim": case.text,
                "steps": steps,
                "raw": e.raw_prediction,
                "status": e.status,
                "reason": e.stop_reason,
                "verdict": e.verdict,
                "citations": e.citations,
                "missing": e.missing_facts,
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-page", action="store_true")
    args = parser.parse_args()
    rows = list(examples())
    for r in rows:
        print(
            r["id"],
            r["status"],
            r["verdict"],
            r["reason"],
            [x["evidence_id"] for x in r["citations"]],
        )
    if args.refresh_page:
        target = ROOT / "docs/cases/replay.js"
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(
            "window.veriAgentCases = " + json.dumps(rows, ensure_ascii=False, indent=2) + ";\n",
            encoding="utf8",
        )
