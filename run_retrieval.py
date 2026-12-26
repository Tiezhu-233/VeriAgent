import argparse
import asyncio

from src.retrieval.pipeline import RetrievalPipeline
from src.utils.config_loader import ROOT, load_settings

load_config_with_env = load_settings


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-i", "--input")
    p.add_argument("-o", "--output")
    p.add_argument("-c", "--config", default=ROOT / "config/retrieval_config.yaml")
    p.add_argument("--strategy", choices=["bm25", "embedding", "hybrid"])
    p.add_argument("-n", "--limit", type=int)
    p.add_argument("--no-fetch", action="store_true")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--concurrency", type=int, default=1)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    cfg = load_settings(
        args.config,
        {
            "rerank": {"strategy": args.strategy},
            "run": {"fetch_content": False if args.no_fetch else None},
        },
    )
    rows = RetrievalPipeline.load_predictions(
        args.input or cfg["paths"]["input_dataset"], args.limit
    )
    print("Selected", len(rows), "backend", cfg["retrieval"]["backend"])
    if args.dry_run:
        return 0
    pipeline = RetrievalPipeline(cfg)
    results = asyncio.run(
        pipeline.process_batch_async(
            rows,
            args.output,
            not args.no_resume and cfg["run"].get("resume", True),
            args.concurrency,
        )
    )
    print("Completed", len(results), "errors", sum(r.status == "error" for r in results))
    return int(any(r.status == "error" for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
