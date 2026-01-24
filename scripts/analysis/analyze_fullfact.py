import json
from collections import Counter, defaultdict
import re
from datetime import datetime

INPUT_JSONL = "data/fullfact_dataset/full_fact_image_processed.jsonl"   # 修改为你的路径


# -----------------------------
# 多行 JSON 解析器（适配 FullFact）
# -----------------------------
def parse_multiline_jsonl(path):
    items = []
    buf = ""
    brace = 0

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if "{" in line:
                brace += line.count("{")
            if "}" in line:
                brace -= line.count("}")

            buf += line

            if brace == 0 and buf.strip():
                try:
                    items.append(json.loads(buf))
                except Exception as e:
                    print("解析失败:", e)
                buf = ""

    return items


# -----------------------------
# 统计函数
# -----------------------------
def analyze_fullfact(items):

    total = len(items)

    has_image = 0
    no_image = 0

    label_counter = Counter()
    binary_counter = Counter()
    issue_counter = Counter()
    domain_counter = Counter()
    evidence_count = []
    image_count = 0
    blurred_count = 0
    date_counter = Counter()

    missing_blur_paths = []
    missing_raw_paths = []

    for obj in items:

        # ——— 图片统计 ———
        imgs = obj.get("image_data", [])
        if imgs and len(imgs) > 0:
            has_image += 1
            image_count += len(imgs)

            for im in imgs:
                path = im.get("blurred_image")
                if path:
                    blurred_count += 1
                else:
                    missing_blur_paths.append(obj.get("claim_id"))
        else:
            no_image += 1

        # ——— 标签统计 ———
        label_counter[obj.get("claim_label", "UNKNOWN")] += 1
        binary_counter[obj.get("binary_label", "UNKNOWN")] += 1

        # ——— issue 统计 ———
        for issue in obj.get("issues", []):
            issue_counter[issue] += 1

        # ——— evidence 统计 ———
        evidence_count.append(len(obj.get("evidence", [])))

        # ——— URL 域名统计 ———
        url = obj.get("url", "")
        if url:
            m = re.findall(r"https?://([^/]+)/?", url)
            if m:
                domain_counter[m[0]] += 1

        # ——— 日期统计（按月） ———
        date_str = obj.get("date_posted")
        if date_str:
            try:
                dt = datetime.strptime(date_str, "%Y-%m-%d")
                date_counter[f"{dt.year}-{dt.month:02d}"] += 1
            except:
                pass

    # -----------------------------
    # 打印 Summary
    # -----------------------------
    print("\n==================== 数据集总体情况 ====================")
    print(f"总条目数: {total}")
    print(f"有图片的条目: {has_image}")
    print(f"无图片的条目: {no_image}")
    print(f"\n图片总数（image_src）: {image_count}")
    print(f"模糊图数量（blurred_image）: {blurred_count}")

    print("\n==================== 标签统计 ====================")
    print("claim_label:")
    for k, v in label_counter.items():
        print(f"  {k}: {v}")

    print("\nbinary_label:")
    for k, v in binary_counter.items():
        print(f"  {k}: {v}")

    print("\n==================== 话题（issues）分布 ====================")
    for k, v in issue_counter.items():
        print(f"  {k}: {v}")

    print("\n==================== 证据（evidence）统计 ====================")
    print(f"平均 evidence 数量: {sum(evidence_count) / len(evidence_count):.2f}")
    print(f"最大 evidence 数量: {max(evidence_count)}")
    print(f"最小 evidence 数量: {min(evidence_count)}")

    print("\n==================== URL 域名分布 ====================")
    for k, v in domain_counter.most_common(10):
        print(f"  {k}: {v}")

    print("\n==================== 按月份分布 ====================")
    for k, v in sorted(date_counter.items()):
        print(f"  {k}: {v}")

    print("\n==================== 缺失模糊图（blurred_image）的条目 ====================")
    if missing_blur_paths:
        for cid in missing_blur_paths:
            print("  claim_id:", cid)
    else:
        print("  无缺失")

    print("\n==================== 分析完成 ====================\n")


# -----------------------------
# 主入口
# -----------------------------
if __name__ == "__main__":
    print("Loading JSONL...")
    items = parse_multiline_jsonl(INPUT_JSONL)
    print(f"Loaded {len(items)} entries.\n")

    analyze_fullfact(items)
