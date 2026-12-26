"""Export the same IDs for standard, prompted and supplied-evidence training variants."""

import argparse
import json
from pathlib import Path

from src.data.loaders import identifier, iter_objects
from src.data.manifest import read_manifest


def export(manifest, directory, sources_path):
    rows = read_manifest(manifest)
    source_map = {}
    for _, doc in iter_objects(sources_path):
        key = identifier(doc)
        if key in source_map:
            raise ValueError("duplicate source id")
        source_map[key] = doc["sources"]
    missing = {r.claim.claim_id for r in rows} - source_map.keys()
    if missing:
        raise ValueError(f"missing evidence IDs: {sorted(missing)}")
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=False)
    for variant in ("qwen", "qwen_with_prompt", "qwen_rag"):
        data = []
        for r in rows:
            claim = r.claim
            user = [{"type": "image", "image": path} for path in claim.image_refs]
            prefix = ""
            if variant == "qwen_rag":
                evidence = "\n\n".join(
                    f"[Source {n}]\nTitle: {x['title']}\nContent: {x['text']}\nURL: {x['url']}"
                    for n, x in enumerate(source_map[claim.claim_id], 1)
                )
                prefix = f"=== Retrieved Evidence ===\n{evidence}\n\n=== Claim to Verify ===\n"
            instruction = (
                f"{prefix}Claim: {claim.text}\nDetermine the truthfulness and explain briefly."
            )
            if variant == "qwen_with_prompt":
                instruction += "\nRules (strict): use a label and quote specific evidence."
            user.append({"type": "text", "text": instruction})
            data.append(
                {
                    "claim_id": claim.claim_id,
                    "messages": [
                        {"role": "user", "content": user},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": r.reference.reference_text or r.reference.label,
                                }
                            ],
                        },
                    ],
                }
            )
        (out / (variant + ".json")).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--sources", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    export(args.manifest, args.output, args.sources)
