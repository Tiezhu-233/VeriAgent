"""Select a reproducible development review queue. No machine-generated source annotations."""

import argparse
import json
import re
from pathlib import Path

from src.data.loaders import DEFAULT_INPUT, load_records
from src.data.manifest import fingerprint


def shortlist(rows):
    for label in ("True", "False", "Unverifiable"):
        options = [r for r in rows if r.reference.label == label]
        options.sort(
            key=lambda r: (not bool(re.search(r"\d", r.claim.text)), fingerprint(r.claim.claim_id))
        )
        for r in options[:8]:
            yield {
                "claim_id": r.claim.claim_id,
                "text": r.claim.text,
                "reference_label": label,
                "image_available": r.claim.image_readable,
                "contains_number": bool(re.search(r"\d", r.claim.text)),
                "review_status": "pending",
                "event_group": None,
                "as_of": None,
                "verified_passages": [],
                "visual_mismatch": None,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="runs/audit/review.json")
    args = p.parse_args()
    out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    rows = list(shortlist(load_records(DEFAULT_INPUT.with_name("val_qwen.json"))))
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf8")
    print("Validation review candidates", len(rows), "annotated 0")
