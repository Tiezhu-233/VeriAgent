"""Legacy search diagnostic. Live calls require an explicit --online invocation."""

import argparse

from src.data.loaders import load_records
from src.services.checks import build_dependencies, run_check
from src.utils.config_loader import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    if args.online:
        from src.retrieval.pipeline import RetrievalPipeline

        pipeline = RetrievalPipeline(load_settings("config/retrieval_config.yaml"))
        case = load_records(limit=1)[0].claim
        r = pipeline.process_single({"claim_id": case.claim_id, "claim": case.text})
        print(case.claim_id, r.status, r.error, r.usage)
        return int(r.status == "error")
    deps = build_dependencies(load_settings("config/profiles/replay.yaml"))
    ep = run_check(load_records("tests/fixtures/six.jsonl")[0].claim, deps)
    print(ep.status, ep.stop_reason, ep.usage)
    return int(ep.verdict != "False")


if __name__ == "__main__":
    raise SystemExit(main())
