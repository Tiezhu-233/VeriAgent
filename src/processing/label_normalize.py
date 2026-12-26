from src.data.labels import normalize_label
from src.utils.config_loader import load_config

from .parse_fullfact_jsonl import parse_multiline_json as read_rows
from .parse_fullfact_jsonl import save_jsonl


def legacy_binary_v1(label: str) -> str:
    """
    将原始标签标准化为 "True", "False" 或 "unknown"
    """
    if not label:
        return "unknown"

    s = label.strip().lower()

    # ---------------------------------------------------------
    # 1. 判定为 FALSE 的情况 (优先判断，覆盖面更广)
    # ---------------------------------------------------------
    # 包含这些词通常意味着 False
    false_keywords = [
        "false",
        "incorrect",
        "misleading",
        "unsupported",
        "unproven",
        "no evidence",
        "context",
        "partly",
        "half",
        "mixture",
        "wrong",
        "fake",
        "scam",
        "not real",
        "not genuine",
        "doesn't show",
        "not quite",
        "isn't true",
        "not true",
        "untrue",
        "lie",
        "manipulated",
    ]

    if any(k in s for k in false_keywords):
        return "False"

    # 特殊句式检查 (针对 "This isn't...", "Not right" 等)
    if s.startswith("not ") or "isn't" in s or "doesn't" in s:
        return "False"

    # ---------------------------------------------------------
    # 2. 判定为 TRUE 的情况
    # ---------------------------------------------------------
    # 包含这些词通常意味着 True (需排除否定词)
    true_keywords = [
        "true",
        "correct",
        "accurate",
        "mostly true",
        "supported",
        "right",
        "yes",
        "genuine",
    ]

    # 只有当包含肯定词，且不包含否定词时，才判定为 True
    if any(k in s for k in true_keywords):
        # 双重保险：再次检查句子中是否隐含否定 (防止 "not correct", "not right")
        if "not " not in s and "un" not in s and "isn't" not in s:
            return "True"

    # ---------------------------------------------------------
    # 3. 兜底逻辑
    # ---------------------------------------------------------
    # 简单前缀匹配
    if s.startswith("true"):
        return "True"
    if s.startswith("false"):
        return "False"

    # 如果都匹配不上 (例如很长的描述性句子但没有关键词)，则标记为 unknown
    return "unknown"


def normalize_to_binary(label):
    """Deprecated compatibility name. The current mapping keeps all four labels."""
    return normalize_label(label, annotation=True)


def parse_multiline_json(in_path, out_path):
    changes = []
    rows = read_rows(in_path)
    for row in rows:
        raw = row.get("raw_label", row.get("claim_label", row.get("label")))
        old = legacy_binary_v1(str(row.get("claim_label") or raw or ""))
        new = normalize_label(str(raw or "").strip().rstrip("."), annotation=True)
        row.update(raw_label=raw, label=new, label_version="v2", review_required=new is None)
        if old != new:
            changes.append(
                {
                    "claim_id": row["claim_id"],
                    "raw": raw,
                    "legacy_binary_v1": old,
                    "v2": new,
                    "review_required": new is None,
                }
            )
    save_jsonl(rows, out_path)
    save_jsonl(changes, str(out_path) + ".changes.jsonl")


def main():
    paths = load_config()["paths"]
    parse_multiline_json(paths["image_processed_dataset"], paths["label_processed_dataset"])


if __name__ == "__main__":
    main()
