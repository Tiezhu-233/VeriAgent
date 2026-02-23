#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import os
import random
from pathlib import Path
from typing import List, Dict, Any, Tuple


def detect_format(path: Path) -> str:
    """Return 'json' for JSON list, 'jsonl' for JSON Lines."""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("["):
                return "json"
            if s.startswith("{"):
                return "jsonl"
            # fallback: keep reading
    # default assume jsonl if empty/unknown
    return "jsonl"


def read_records(path: Path, fmt: str) -> List[Dict[str, Any]]:
    if fmt == "json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {path}, got: {type(data)}")
        return data
    else:
        records = []
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                s = line.strip()
                if not s:
                    continue
                try:
                    records.append(json.loads(s))
                except json.JSONDecodeError as e:
                    raise ValueError(f"JSONL parse error at line {i}: {e}") from e
        return records


def write_records(path: Path, records: List[Dict[str, Any]], fmt: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        with path.open("w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
    else:
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def split_indices(n: int, train_ratio: float, valid_ratio: float, test_ratio: float) -> Tuple[int, int, int]:
    if n <= 0:
        return 0, 0, 0

    total = train_ratio + valid_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total}")

    n_train = int(n * train_ratio)
    n_valid = int(n * valid_ratio)
    n_test = n - n_train - n_valid  # remainder to test (guarantee sum=n)

    # Optional: avoid empty splits for very small datasets (comment out if you don't want this)
    # Ensure at least 1 in each split when n>=3
    if n >= 3:
        if n_train == 0: n_train = 1
        if n_valid == 0: n_valid = 1
        n_test = n - n_train - n_valid
        if n_test <= 0:
            # steal from train if needed
            n_test = 1
            n_train = max(1, n - n_valid - n_test)

    return n_train, n_valid, n_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="query_gen_train.json", help="Input JSON or JSONL file")
    ap.add_argument("--outdir", type=str, default="splits", help="Output directory")
    ap.add_argument("--train", type=float, default=0.90, help="Train ratio")
    ap.add_argument("--valid", type=float, default=0.05, help="Valid ratio")
    ap.add_argument("--test", type=float, default=0.05, help="Test ratio")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--shuffle", action="store_true", help="Shuffle before split (recommended)")
    args = ap.parse_args()

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input file not found: {in_path}")

    fmt = detect_format(in_path)
    records = read_records(in_path, fmt)

    n = len(records)
    rnd = random.Random(args.seed)
    idx = list(range(n))
    if args.shuffle:
        rnd.shuffle(idx)

    n_train, n_valid, n_test = split_indices(n, args.train, args.valid, args.test)

    train_idx = idx[:n_train]
    valid_idx = idx[n_train:n_train + n_valid]
    test_idx  = idx[n_train + n_valid:n_train + n_valid + n_test]

    train_records = [records[i] for i in train_idx]
    valid_records = [records[i] for i in valid_idx]
    test_records  = [records[i] for i in test_idx]

    outdir = Path(args.outdir)
    suffix = ".json" if fmt == "json" else ".jsonl"

    write_records(outdir / f"train{suffix}", train_records, fmt)
    write_records(outdir / f"valid{suffix}", valid_records, fmt)
    write_records(outdir / f"test{suffix}",  test_records,  fmt)

    print(f"Detected format: {fmt}")
    print(f"Total: {n} | train: {len(train_records)} | valid: {len(valid_records)} | test: {len(test_records)}")
    print(f"Saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
