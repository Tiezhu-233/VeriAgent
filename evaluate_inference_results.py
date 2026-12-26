"""Evaluate explicit prediction files against a fixed ID set. No downloads on import."""

import argparse
import json
from pathlib import Path

from src.data.labels import extract_verdict as extract_verdict
from src.data.loaders import DEFAULT_INPUT
from src.data.manifest import read_manifest
from src.evaluation.adapters import (
    extract_claim_id_from_prediction as extract_claim_id_from_prediction,
)
from src.evaluation.adapters import ground_truth, load_ground_truth_from_test_data
from src.evaluation.adapters import (
    load_ground_truth_from_fullfact as load_ground_truth_from_fullfact,
)
from src.evaluation.adapters import load_results as load_results
from src.evaluation.metrics import calculate_metrics as calculate_metrics
from src.evaluation.metrics import compare_two_results as compare_two_results
from src.evaluation.metrics import evaluate_with_ground_truth as evaluate_with_ground_truth
from src.evaluation.report import discover, generate_report
from src.evaluation.text import calculate_bleu_score as calculate_bleu_score
from src.evaluation.text import calculate_rouge_score as calculate_rouge_score
from src.evaluation.text import (
    calculate_text_generation_metrics as calculate_text_generation_metrics,
)

extract_ground_truth_verdict = extract_verdict


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--manifest")
    g.add_argument("--test-data", "--ground-truth", default=DEFAULT_INPUT)
    p.add_argument("--results-dir", default="data/inference_results")
    p.add_argument("--results", "--file1")
    p.add_argument("--file2")
    p.add_argument("--output")
    p.add_argument("--json-output")
    p.add_argument("--strict", action="store_true")
    args = p.parse_args(argv)
    try:
        run_manifest = Path(args.results_dir) / "manifest.json"
        if (
            not args.manifest
            and not args.results
            and args.test_data == DEFAULT_INPUT
            and run_manifest.exists()
        ):
            args.manifest = run_manifest
        truth = (
            ground_truth(read_manifest(args.manifest))
            if args.manifest
            else load_ground_truth_from_test_data(args.test_data)
        )
        files = [Path(v) for v in (args.results, args.file2) if v] or discover(args.results_dir)
        report = generate_report({str(f): f for f in files}, args.output, truth)
        if args.json_output:
            Path(args.json_output).write_text(report, encoding="utf8")
        print(report)
        if args.strict and any(
            not s.get("complete", True) or s.get("failed") for s in json.loads(report).values()
        ):
            return 1
    except (OSError, ValueError, KeyError) as e:
        p.error(str(e))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
