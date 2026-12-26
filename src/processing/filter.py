import base64
from collections import Counter
from io import BytesIO
from pathlib import Path

from src.utils.config_loader import load_config

from .parse_fullfact_jsonl import parse_multiline_json, save_jsonl


def image_status(item):
    src = item.get("image_src", "") if isinstance(item, dict) else ""
    if not isinstance(src, str):
        return "invalid"
    if src.startswith(("https://", "http://")):
        return "link_only"
    if src.startswith("data:image"):
        from PIL import Image

        try:
            with Image.open(BytesIO(base64.b64decode(src.partition(",")[2]))) as im:
                im.verify()
            return "embedded"
        except (ValueError, OSError):
            pass
    return "invalid"


def parse_and_filter(in_path, out_path):
    counts = Counter()
    keep = []
    text = []
    for row in parse_multiline_json(in_path):
        text.append({"claim_id": row["claim_id"], "claim": row["claim"]})
        images = row.get("image_data") or []
        status = [image_status(img) for img in images] if isinstance(images, list) else ["invalid"]
        counts.update(status or ["empty"])
        if any(s != "invalid" for s in status):
            keep.append(row)
    save_jsonl(keep, out_path)
    save_jsonl(text, Path(out_path).with_suffix(".text.jsonl"))
    print(dict(counts))
    return counts


def main():
    paths = load_config()["paths"]
    parse_and_filter(paths["processed_dataset"], paths["filtered_dataset"])


if __name__ == "__main__":
    main()
