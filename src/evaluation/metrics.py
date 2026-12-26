from collections import Counter

from src.data.labels import CLASSES, extract_verdict, normalize_label

from .adapters import extract_claim_id_from_prediction, prediction


def calculate_metrics(predictions, references, classes=CLASSES):
    if len(predictions) != len(references) or not references:
        raise ValueError("invalid denominator")
    pairs = list(zip(predictions, references))
    correct = sum(a == b and a is not None for a, b in pairs)
    f1 = {}
    for c in classes:
        positives = predictions.count(c) + references.count(c)
        f1[c] = 2 * sum(a == b == c for a, b in pairs) / positives if positives else 0
    return {
        "total": len(pairs),
        "correct": correct,
        "accuracy": correct / len(pairs),
        "macro_f1": sum(f1.values()) / len(classes),
        "per_class_f1": f1,
        "mixture": predictions.count("Mixture"),
    }


def evaluate_with_ground_truth(results, ground_truth):
    if not ground_truth:
        raise ValueError("explicit ground truth required")
    counts = Counter(map(extract_claim_id_from_prediction, results))
    index = {extract_claim_id_from_prediction(r): r for r in results}
    duplicate = sorted(k for k, n in counts.items() if n > 1)
    extra = sorted(set(counts) - ground_truth.keys() - {""})
    missing = sorted(ground_truth.keys() - counts.keys())
    failed = []
    invalid = []
    cancelled = []
    predictions = []
    refs = []
    for key, truth in ground_truth.items():
        ref = (
            normalize_label(truth["label"])
            if "label" in truth
            else extract_verdict(truth.get("reference_text", truth.get("ground_truth")))
        )
        if ref is None:
            raise ValueError(f"invalid ground truth: {key}")
        refs.append(ref)
        row = index.get(key, {})
        value = prediction(row)
        if counts[key] != 1:
            value = None
        elif row.get("status") in ("failed", "error", "cancelled"):
            (cancelled if row["status"] == "cancelled" else failed).append(key)
            value = None
        elif not value:
            invalid.append(key)
        predictions.append(value)
    stats = calculate_metrics(predictions, refs)
    success = sum(v is not None for v in predictions)
    return {
        **stats,
        "matched": len(refs) - len(missing),
        "unmatched": counts[""] + sum(counts[k] for k in extra),
        "missing": len(missing),
        "failed": len(failed),
        "invalid": len(invalid),
        "cancelled": len(cancelled),
        "extra": len(extra),
        "duplicate": len(duplicate),
        "missing_ids": missing,
        "duplicate_ids": duplicate,
        "extra_ids": extra,
        "failed_ids": failed,
        "invalid_ids": invalid,
        "cancelled_ids": cancelled,
        "success_accuracy": stats["correct"] / success if success else None,
        "complete": not any((missing, extra, duplicate, counts[""], failed, cancelled, invalid)),
    }


def compare_two_results(results1, results2, ground_truth):
    def indexed(rows):
        counts = Counter(map(extract_claim_id_from_prediction, rows))
        return {
            extract_claim_id_from_prediction(r): prediction(r)
            for r in rows
            if counts[extract_claim_id_from_prediction(r)] == 1
            and r.get("status") not in ("failed", "cancelled", "error")
        }

    a, b = map(indexed, (results1, results2))
    details = {}
    for k, ref in ground_truth.items():
        left, right = a.get(k), b.get(k)
        details[k] = (
            "failure"
            if not left or not right
            else {
                (True, True): "both_correct",
                (False, False): "both_wrong",
                (True, False): "regressed",
                (False, True): "improved",
            }[left == ref["label"], right == ref["label"]]
        )
    changes = {
        key: (
            "both_failed"
            if not a.get(key) and not b.get(key)
            else "recovered"
            if not a.get(key)
            else "new_failure"
        )
        for key, status in details.items()
        if status == "failure"
    }
    return {"counts": dict(Counter(details.values())), "pairs": details, "failure_changes": changes}
