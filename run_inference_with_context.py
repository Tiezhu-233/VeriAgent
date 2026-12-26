import argparse
from pathlib import Path

from src.reasoning.inference import ContextAwareInference, RAGInferencePipeline
from src.services.checks import build_dependencies
from src.utils.config_loader import ROOT, load_settings


def main(argv=None):
    p = argparse.ArgumentParser()
    for flag in ("retrieval-results", "test-data", "base-model", "lora-adapter"):
        p.add_argument("--" + flag)
    p.add_argument("--output", default="runs/rag/results.json")
    p.add_argument("--config", default=ROOT / "config/agent_config.yaml")
    p.add_argument("--top-k", type=int)
    p.add_argument("--limit", type=int)
    for flag in ("no-context", "with-images", "compare", "skip-lora", "dry-run", "given-evidence"):
        p.add_argument("--" + flag, action="store_true")
    args = p.parse_args(argv)
    cfg = load_settings(
        args.config,
        {
            "model": {
                "base_model_path": args.base_model,
                "lora_adapter_path": "none" if args.skip_lora else args.lora_adapter,
            },
            "agent": {"top_k_context": args.top_k},
            "retrieval": {"backend": "given" if args.given_evidence else None},
        },
    )
    given = cfg["retrieval"]["backend"] == "given"
    inference = ContextAwareInference(top_k_sources=cfg["agent"]["top_k_context"])
    inference.cfg = cfg
    retrieval = args.retrieval_results
    if not given and not retrieval and (args.compare or not args.no_context):
        retrieval = ROOT / "runs/retrieval/retrieval_results.jsonl"
    pipeline = RAGInferencePipeline(
        inference,
        retrieval,
        args.test_data or (None if retrieval and not given else cfg["paths"]["input_dataset"]),
        args.output,
    )
    rows = pipeline.select(args.limit, args.with_images, given)
    print("Selected", len(rows), "backend", cfg["model"]["backend"])
    if args.dry_run:
        return 0
    inference.dependencies = build_dependencies(cfg, retrieval=False)
    failed = False
    for enabled in [True, False] if args.compare else [not args.no_context]:
        inference.use_context = enabled
        path = Path(args.output)
        if args.compare:
            suffix = "_with_context" if enabled else "_without_context"
            pipeline.output_path = path.with_name(path.stem + suffix + path.suffix)
        results = pipeline.run_selected(rows, given, persist=True)
        pipeline.save_results(results)
        failed |= any(
            r["status"] == "failed" and r["stop_reason"] != "classification_only" for r in results
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
