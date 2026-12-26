"""VeriAgent 2.0 batch runner. Labels never enter the inference call."""

import argparse
import json
from pathlib import Path

from src.data.labels import normalize_label
from src.data.loaders import load_records
from src.services.checks import build_dependencies
from src.storage.run_store import RunStore
from src.utils.config_loader import ROOT, load_settings

_normalise_label = normalize_label
load_config = load_settings


def load_dataset(path, limit=None, *, root=None):
    return [
        {
            "claim_id": r.claim.claim_id,
            "claim": r.claim.text,
            "image_path": next(iter(r.claim.image_refs), None),
            "label": r.reference.label,
        }
        for r in load_records(path, limit=limit, root=root)
    ]


def load_qwen_json(path, limit=None, image_base_dir=None):
    return load_dataset(path, limit, root=image_base_dir)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=ROOT / "config/agent_config.yaml")
    p.add_argument("--input", "--test-data")
    p.add_argument("--output")
    p.add_argument("--ground-truth")
    p.add_argument("--base-model")
    p.add_argument("--lora-adapter")
    p.add_argument("--mode")
    p.add_argument("--with-images", action="store_true")
    p.add_argument("--image-policy", choices=("optional", "required", "disabled"))
    p.add_argument("--limit", type=int)
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--retry-failed", action="store_true")
    return p.parse_args(argv)


def prepare(args):
    cfg = load_settings(
        args.config,
        {
            "paths": {"input_dataset": args.input, "output_file": args.output},
            "input": {
                "image_policy": args.image_policy or ("optional" if args.with_images else None)
            },
            "model": {"base_model_path": args.base_model, "lora_adapter_path": args.lora_adapter},
            "agent": {"verdict_prompt_style": args.mode},
        },
    )
    # Replacing the input must never bind an unrelated reference file.
    reference = cfg["paths"]["reference_dataset"]
    if args.ground_truth:
        reference = str((Path(cfg["root"]) / args.ground_truth).resolve())
    elif (
        args.input
        and reference
        and cfg["paths"]["input_dataset"] != load_settings(args.config)["paths"]["input_dataset"]
    ):
        reference = None
    cfg["paths"]["reference_dataset"] = reference
    settings = cfg["input"].copy()
    if settings["image_policy"] == "required" and not args.dry_run:
        # Keep every failed case in the denominator. The runner records image_missing.
        settings["image_policy"] = "optional"
    rows = load_records(
        cfg["paths"]["input_dataset"],
        limit=args.limit,
        **settings,
        given=cfg["retrieval"]["backend"] == "given",
    )
    return cfg, rows


def main(argv=None):
    args = parse_args(argv)
    cfg, rows = prepare(args)
    cases = [r.claim for r in rows]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "count": len(cases),
                    "claim_ids": [c.claim_id for c in cases],
                    "images_readable": sum(c.image_readable for c in cases),
                    "dry_run": True,
                }
            )
        )
        return 0
    mode = cfg["agent"]["verdict_prompt_style"]
    deps = build_dependencies(cfg, retrieval=mode != "no_retrieval")
    print(
        json.dumps(
            {
                "model": cfg["model"]["backend"],
                "retrieval": cfg["retrieval"]["backend"],
                "mode": mode,
                "adapter_requested": bool(cfg["model"]["lora_adapter_path"]),
                "query_engine": bool(deps.query_engine),
            }
        )
    )
    dest = Path(cfg["paths"]["output_file"])
    legacy = dest.suffix.casefold() == ".json"
    if dest.name.casefold() in {"manifest.json", "summary.json"}:
        raise ValueError("reserved output name")
    if (
        legacy
        and dest.exists()
        and not ((args.resume or args.retry_failed) and dest.with_suffix(".jsonl").exists())
    ):
        raise ValueError("legacy output exists, use a new directory or resume a matching run")
    store = RunStore(
        dest.with_suffix(".jsonl") if legacy else dest,
        cfg,
        cases,
        ground_truth=cfg["paths"]["reference_dataset"]
        or (cfg["paths"]["input_dataset"] if all(r.reference.label for r in rows) else None),
        resume=args.resume or args.retry_failed,
    )
    for row in rows:
        result = store.record(
            row.claim,
            deps,
            sources=row.sources if cfg["retrieval"]["backend"] == "given" else None,
            retry_failed=args.retry_failed,
        )
        if not args.quiet:
            print(row.claim.claim_id, result["status"], result["stop_reason"])
    if legacy:
        from src.observability.writer import write

        write(dest, {"summary": store.summary(), "results": list(store.results.values())})
    print(json.dumps(store.summary()))
    return int(
        any(
            r["status"] == "failed" and r["stop_reason"] != "classification_only"
            for r in store.results.values()
        )
    )


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, ImportError) as e:
        raise SystemExit(str(e)) from None
