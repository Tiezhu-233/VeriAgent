import argparse
import json
from itertools import combinations
from pathlib import Path

from src.data.manifest import read_manifest


def audit(paths):
    specs = []
    for path in paths:
        read_manifest(path)
        specs.append(json.loads(Path(path).read_text(encoding="utf8")))
    out = []
    for a, b in combinations(specs, 2):
        left, right = map(set, (a["claim_ids"], b["claim_ids"]))
        row = {
            "splits": [a["split"], b["split"]],
            "shared": len(left & right),
            "left_only": sorted(left - right),
            "right_only": sorted(right - left),
        }
        if a["split"] != b["split"]:
            row["overlap"] = sorted(left & right)
            for key in ["event_group", "text_group", "annotation_url"]:

                def keys(spec):
                    return {item[key] for item in spec["records"] if item.get(key)}

                row[key] = sorted(keys(a) & keys(b))

            def hashes(spec):
                return [
                    (item["claim_id"], int(img["dhash"], 16))
                    for item in spec["records"]
                    for img in item["image_groups"]
                ]

            row["similar_images"] = [
                [s, t] for s, x in hashes(a) for t, y in hashes(b) if (x ^ y).bit_count() <= 5
            ]
        out.append(row)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("manifests", nargs="+")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    results = audit(args.manifests)
    Path(args.output).write_text(json.dumps(results, indent=2), encoding="utf8")
    for row in results:
        print(
            row["splits"],
            "shared",
            row["shared"],
            "left only",
            len(row["left_only"]),
            "right only",
            len(row["right_only"]),
        )
