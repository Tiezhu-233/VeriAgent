import json
from pathlib import Path

from .adapters import load_results
from .metrics import compare_two_results, evaluate_with_ground_truth


def discover(directory):
    d = Path(directory)
    manifest = d / "manifest.json"
    if manifest.exists():
        spec = json.loads(manifest.read_text(encoding="utf8"))
        if spec.get("result_files"):
            return [d / p for p in spec["result_files"]]
    return sorted(
        p
        for p in d.iterdir()
        if p.is_file()
        and p.suffix in (".json", ".jsonl")
        and any(s in p.stem for s in ("inference_", "results", "prediction"))
        and not any(
            s in p.stem for s in ("summary", "trace", "config", "report", "comparison", "analysis")
        )
    )


def generate_report(results_files, output_path=None, ground_truth=None):
    groups = {k: load_results(v) for k, v in results_files.items()}
    if not groups:
        raise ValueError("no results")
    report = {
        k: evaluate_with_ground_truth(v, ground_truth) if ground_truth else {"loaded": len(v)}
        for k, v in groups.items()
    }
    if len(groups) == 2 and ground_truth:
        report["comparison"] = compare_two_results(*groups.values(), ground_truth)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if output_path:
        dest = Path(output_path)
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(text, encoding="utf8")
    return text
