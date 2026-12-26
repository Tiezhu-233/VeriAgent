import hashlib
import json
from pathlib import Path

from .loaders import load_records


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, default=str, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path):
    path = Path(path)
    spec = json.loads(path.read_text(encoding="utf8"))
    if not spec.get("ground_truth"):
        raise ValueError("Manifest has no references, supply a separate ground-truth file")
    file = path.parent / spec["ground_truth"]
    if spec.get("sha256") and spec["sha256"] != digest(file):
        raise ValueError("ground truth fingerprint mismatch")
    records = load_records(
        file,
        id_map=spec.get("id_map"),
        root=path.parent / spec["root"] if spec.get("root") else None,
    )
    index = {r.claim.claim_id: r for r in records}
    ids = spec["claim_ids"]
    if not ids or len(set(ids)) != len(ids) or set(ids) - index.keys():
        raise ValueError("invalid manifest IDs")
    return [index[k] for k in ids]
