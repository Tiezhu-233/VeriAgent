"""Freeze IDs and record every conversion. Never infer identity from claim substrings."""

import argparse
import json
import os
from pathlib import Path

from src.agent.evidence import canonical_url, normalize
from src.data.loaders import adapt, iter_objects
from src.data.manifest import digest, fingerprint


def build_manifest(path, output, split, allow_generate=False):
    path = Path(path).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError("manifest exists, use a new version")
    rows = []
    seen = set()
    mapped = {}
    sha = digest(path)
    for n, item in iter_objects(path):
        try:
            r = adapt(item, path)
        except ValueError as exc:
            if (
                not allow_generate
                or "claim_id" in item
                or "id" in item
                or "claim_id" not in str(exc)
            ):
                raise
            mapped[str(n)] = fingerprint([sha, n])
            r = adapt(item, path, mapped=mapped[str(n)])
        c = r.claim
        key = c.claim_id
        if key in seen:
            raise ValueError(f"duplicate {key}")
        seen.add(key)
        images = []
        for ref in c.image_refs:
            from src.vision.lookup import signature

            bits, _ = signature(ref)
            images.append({"sha256": digest(ref), "dhash": f"{bits:016x}"})
        url = r.reference.annotation_source
        rows.append(
            {
                "claim_id": key,
                "event_group": item.get("event_id") or item.get("event_group"),
                "text_group": fingerprint(normalize(c.text.casefold())),
                "image_groups": images,
                "image_missing": c.image_declared and not c.image_readable,
                "unlabelled": not r.reference.label,
                "annotation_url": canonical_url(url)
                if url and url.startswith(("https:", "http:"))
                else None,
                "label_version": r.reference.mapping_version,
                "published_at": item.get("published_at"),
                "as_of": c.as_of,
            }
        )
    if not rows:
        raise ValueError("empty dataset")
    spec = {
        "split": split,
        "source_count": len(rows),
        "output_count": len(rows),
        "dropped": [],
        "ground_truth": os.path.relpath(path, output.parent),
        "sha256": sha,
        "id_map": mapped,
        "claim_ids": [row["claim_id"] for row in rows],
        "records": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf8") as f:
        json.dump(spec, f, indent=2)
    return spec


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--split", choices=["train", "val", "test"], required=True)
    p.add_argument("--generate-ids", action="store_true")
    args = p.parse_args()
    spec = build_manifest(args.input, args.output, args.split, args.generate_ids)
    print("Frozen", len(spec["claim_ids"]), "IDs")
