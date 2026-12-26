from dataclasses import asdict
from pathlib import Path

from src.data.labels import extract_verdict, normalize_label
from src.data.loaders import identifier, iter_objects, load_records


def ground_truth(records):
    truth = {}
    for r in records:
        key = r.claim.claim_id
        if not key or key in truth or r.reference.label is None:
            raise ValueError(f"invalid reference: {key}")
        truth[key] = {"claim": r.claim.text, **asdict(r.reference)}
    return truth


def load_ground_truth_from_test_data(path):
    return ground_truth(load_records(path, image_policy="disabled"))


load_ground_truth_from_fullfact = load_ground_truth_from_test_data


def extract_claim_id_from_prediction(p):
    try:
        return identifier(p, [p.get(k) for k in ("image", "image_path", "screenshot_path")])
    except ValueError:
        return ""


def prediction(p):
    if "verdict" in p:
        return normalize_label(p["verdict"])
    return extract_verdict(p.get("prediction"))


def load_results(path):
    rows = [r for _, r in iter_objects(Path(path))]
    if len(rows) == 1 and isinstance(rows[0], dict) and "results" in rows[0]:
        rows = rows[0]["results"]
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected results list")
    results = []
    for i, p in enumerate(rows, 1):
        if not isinstance(p, dict) or not {"verdict", "prediction"}.intersection(p):
            raise ValueError(f"{path}:{i}: unknown prediction format")
        label = prediction(p)
        if p.get("schema_version") == "2.0":
            status = p.get("status")
            if status == "resolved" and (
                label not in ("True", "False", "Mixture") or not p.get("citations")
            ):
                label = None
            if status == "insufficient_evidence" and (
                label != "Unverifiable" or not p.get("missing_facts")
            ):
                label = None
            if status not in ("resolved", "insufficient_evidence", "failed", "cancelled"):
                label = None
        results.append(
            {
                **p,
                "claim_id": extract_claim_id_from_prediction(p),
                "verdict": label,
                "parse_status": "parsed" if label else "invalid",
            }
        )
    return results
