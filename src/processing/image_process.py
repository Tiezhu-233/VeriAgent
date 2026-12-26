"""Resolve repairs by exact claim and index. Preserve originals and audit all masking."""

import base64
import re
from io import BytesIO
from pathlib import Path

from PIL import Image

from src.data.loaders import identifier
from src.utils.config_loader import load_config

from .parse_fullfact_jsonl import parse_multiline_json, save_jsonl


def image_name(key, index, kind="raw"):
    if not re.fullmatch(r"[\w-]+", key) or index < 0:
        raise ValueError("invalid image owner")
    return f"{kind}_{key}_{index}.png"


def build_index(items):
    index = {}
    for item in items:
        key = identifier(item)
        for i, img in enumerate(item.get("image_data") or []):
            if (key, i) in index:
                raise ValueError("duplicate image owner")
            index[key, i] = img
    return index


def is_valid_image(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return True
    except (ValueError, OSError):
        return False


def repair(index, folder, key, i):
    path = Path(folder) / image_name(key, i)
    if is_valid_image(path):
        return path
    source = index[key, i].get("image_src") or ""
    if not source.startswith("data:image"):
        return None
    payload = source.partition(",")[2]
    try:
        with Image.open(BytesIO(base64.b64decode(payload + "=" * (-len(payload) % 4)))) as im:
            im.convert("RGB").save(path)
        return path
    except (ValueError, OSError):
        return None


def repair_all():
    from .image_utils import blur_truth_label

    paths = load_config()["paths"]
    items = parse_multiline_json(paths["filtered_dataset"])
    index = build_index(items)
    for (key, i), img in index.items():
        img.pop("blurred_image", None)
        raw = repair(index, paths["image_dir"], key, i)
        img.update(image_index=i, mask_regions=[], review_required=True)
        if not raw:
            continue
        dest = raw.with_name(image_name(key, i, "blur"))
        img["raw_image"] = str(raw)
        changed = blur_truth_label(str(raw), str(dest), img["mask_regions"])
        if is_valid_image(dest):
            img.update(blurred_image=str(dest), review_required=not changed, mask_version="v2")
    for item in items:
        item["image_refs"] = [
            img["blurred_image"] for img in item["image_data"] if img.get("blurred_image")
        ]
    save_jsonl(items, paths["image_processed_dataset"])


if __name__ == "__main__":
    repair_all()
