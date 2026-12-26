"""Freeze the same cases before changing policy. Scripted runs test control flow only."""

import argparse
import json
import math
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from statistics import mean

from src.agent.prompts import templates
from src.data.manifest import digest, read_manifest
from src.evaluation.adapters import ground_truth
from src.evaluation.metrics import compare_two_results, evaluate_with_ground_truth
from src.evaluation.trajectory import audit_trajectory
from src.observability.writer import write
from src.services.checks import build_dependencies
from src.storage.run_store import RunStore
from src.utils.config_loader import ROOT, load_settings, redact

GROUPS = {
    "A": "no_retrieval",
    "B": "single_rag",
    "C": "react_rag",
    "D_plan": "react_rag",
    "D_rerank": "react_rag",
    "D": "react_rag",
    "E": "react_rag",
}


def metrics(results, truth):
    data = [
        {
            **r,
            "verdict": r["raw_prediction"],
            "status": "classification"
            if r["stop_reason"] == "classification_only"
            else r["status"],
        }
        for r in results
    ]
    elapsed = sorted(r["usage"]["duration_ms"] for r in data)
    token_usage = {}
    for field in ("input_tokens", "output_tokens"):
        measured = [r["usage"][field] for r in data if r["usage"].get(field) is not None]
        token_usage[field] = {
            "observed_tasks": len(measured),
            "mean": mean(measured) if measured else None,
        }
    return data, {
        "classification": evaluate_with_ground_truth(data, truth),
        "published": evaluate_with_ground_truth(results, truth)
        if results[0]["mode"] != "no_retrieval"
        else None,
        "resolved": sum(r["status"] == "resolved" for r in data) / len(data)
        if results[0]["mode"] != "no_retrieval"
        else None,
        "token_usage": token_usage,
        "image_readable": sum(r["image_readable"] for r in data),
        "image_used": sum(r["image_used"] for r in data),
        "mean_search_actions": mean(r["usage"]["search_actions"] for r in data),
        "mean_querygen_calls": mean(r["usage"]["querygen_calls"] for r in data),
        "mean_vision_calls": mean(r["usage"]["vision_calls"] for r in data),
        "mean_cache_hits": mean(r["usage"]["cache_hits"] for r in data),
        "mean_search_attempts": mean(r["usage"]["search_attempts"] for r in data),
        "mean_model_calls": mean(r["usage"]["model_calls"] for r in data),
        "mean_fetch_attempts": mean(r["usage"]["fetch_attempts"] for r in data),
        "timeout_rate": sum(
            r["stop_reason"] in ("provider_timeout", "deadline_exceeded") for r in data
        )
        / len(data),
        "p50_ms": elapsed[math.ceil(len(data) * 0.50) - 1],
        "p95_ms": elapsed[math.ceil(len(data) * 0.95) - 1],
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--output")
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    cfg = load_settings(args.config)
    b = cfg["benchmark"]
    if os.getenv("VERIAGENT_DATA") and cfg["profile"] == "independent":
        data = Path(os.environ["VERIAGENT_DATA"]).resolve()
        cfg["retrieval"]["corpus"] = str(data / "independent/corpus.jsonl")
        cfg["vision"]["gallery"] = str(data / "independent/gallery.json")
        b["splits"] = {k: str(data / "manifests" / f"{k}.json") for k in b["splits"]}
    if args.split not in b["splits"]:
        p.error("split not configured")
    source = Path(cfg["root"]) / b["splits"][args.split]
    if not source.is_file():
        p.error(f"missing frozen manifest {source}")
    spec = json.loads(source.read_text(encoding="utf8"))
    if spec.get("split") != args.split:
        p.error("manifest split mismatch")
    rows = read_manifest(source)
    target = Path(args.output or Path(cfg["root"]) / b["output"]) / args.split
    target.mkdir(parents=True, exist_ok=True)
    seed = b.get("seed", 42)
    if cfg["model"]["backend"] == "qwen":
        from transformers import set_seed

        set_seed(seed)
    if (
        cfg["retrieval"]["backend"] == "corpus"
        and cfg["retrieval"]["require_date"]
        and not all(r.claim.as_of for r in rows)
    ):
        p.error("independent benchmark requires per-case as_of dates")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    freeze = {
        "config": redact(cfg),
        "source_sha256": digest(source),
        "claim_ids": [r.claim.claim_id for r in rows],
        "seed": seed,
        "commit": commit,
        "prompt_version": templates()["version"],
        "prompt_sha256": digest(ROOT / "config/agent_prompts.yaml"),
        "protocol": "control_flow_only"
        if cfg["model"]["backend"] == "scripted"
        else cfg["retrieval"]["backend"],
    }
    frozen = target / "benchmark.json"
    if frozen.exists() and json.loads(frozen.read_text(encoding="utf8")) != freeze:
        p.error("frozen configuration mismatch")
    write(frozen, freeze)
    report = {"protocol": freeze["protocol"], "groups": {}, "pairs": {}}
    predictions = {}
    model = None
    for group in b["groups"]:
        chosen = [r for r in rows if group != "E" or r.claim.image_refs]
        if not chosen:
            report["groups"][group] = {"skipped": "no_readable_images"}
            continue
        policy = {
            **cfg["agent"],
            "verdict_prompt_style": GROUPS[group],
            "planner_enabled": group in ("D_plan", "D", "E"),
            "cross_round_rerank": group in ("D_rerank", "D", "E"),
            "vision_lookup": group == "E",
        }
        actual = {**cfg, "agent": policy}
        if cfg["retrieval"]["backend"] != "given":
            # Only the evaluation side knows the annotation URLs. Never send them to QueryGen.
            urls = [
                r.reference.annotation_source
                for r in rows
                if (r.reference.annotation_source or "").startswith(("https://", "http://"))
            ]
            actual["retrieval"] = {
                **cfg["retrieval"],
                "exclude_urls": sorted(set(cfg["retrieval"]["exclude_urls"] + urls)),
            }
        deps = build_dependencies(actual, retrieval=group != "A")
        if model is not None:
            deps = replace(deps, model=model)
        else:
            model = deps.model
        store = RunStore(
            target / group / "results.jsonl",
            actual,
            [r.claim for r in chosen],
            ground_truth=source.parent / spec["ground_truth"],
            resume=args.resume or args.retry_failed,
        )
        results = []
        for row in chosen:
            result = store.record(row.claim, deps, retry_failed=args.retry_failed)
            results.append(result)
            if result["trace_ref"]:
                events = [
                    json.loads(line)
                    for line in (store.folder / result["trace_ref"])
                    .read_text(encoding="utf8")
                    .splitlines()
                ]
                issues = audit_trajectory(
                    result,
                    events,
                    forbidden=["web_search", "fetch_page_content"] if group == "A" else [],
                )
                if issues:
                    raise ValueError(f"{row.claim.claim_id}: {issues}")
        truth = ground_truth(chosen)
        predictions[group], report["groups"][group] = metrics(results, truth)
        for left in {
            "B": ["A"],
            "C": ["B"],
            "D_rerank": ["C"],
            "D_plan": ["C"],
            "D": ["C", "D_plan", "D_rerank"],
            "E": ["D"],
        }.get(group, []):
            if left in predictions:
                report["pairs"][left + "->" + group] = compare_two_results(
                    predictions[left], predictions[group], truth
                )
    write(target / "paired.json", report)
    print(report["protocol"], target / "paired.json")
    return report


if __name__ == "__main__":
    main()
