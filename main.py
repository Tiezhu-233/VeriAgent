"""Versioned Full Fact data pipeline. Inspect each stage before importing optional dependencies."""

import argparse
import importlib
from pathlib import Path

from src.utils.config_loader import load_config

STAGES = {
    "fetch_urls": ("crawler.fetch_all_urls", [], "url_source_file"),
    "spider": ("crawler.spider", ["url_source_file"], "raw_dataset"),
    "parse": ("processing.parse_fullfact_jsonl", ["raw_dataset"], "processed_dataset"),
    "filter": ("processing.filter", ["processed_dataset"], "filtered_dataset"),
    "download_images": ("processing.image_download", ["filtered_dataset"], "image_dir"),
    "process_image": (
        "processing.image_process",
        ["filtered_dataset", "image_dir"],
        "image_processed_dataset",
    ),
    "normalize_labels": (
        "processing.label_normalize",
        ["image_processed_dataset"],
        "label_processed_dataset",
    ),
    "extract_reasoning": (
        "processing.extract_core_reasoning_llm",
        ["label_processed_dataset"],
        "llm_processed_dataset",
    ),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=STAGES, nargs="?")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    if not args.task and not args.dry_run:
        p.error("specify a stage")
    cfg = load_config()
    paths = {**cfg["paths"], **cfg["crawler"]}
    missing = []
    for step in [args.task] if args.task else STAGES:
        module, inputs, out = STAGES[step]
        print(step, [paths[key] for key in inputs], "->", paths[out])
        for k in inputs:
            path = Path(paths[k])
            if not (
                path.is_dir() and any(path.glob("raw_*.png"))
                if k == "image_dir"
                else path.is_file() and path.stat().st_size
            ):
                missing.append(str(path))
    if missing:
        p.error("missing inputs: " + ", ".join(missing))
    if args.dry_run:
        return
    m = importlib.import_module("src." + module)
    (m.repair_all if args.task == "process_image" else m.main)()


if __name__ == "__main__":
    main()
