"""
从 inference_with_context_with_context.json 和 inference_with_context_without_context.json
提取 prediction，匹配 fullfact_with_reasoning.jsonl 中的 ground truth，
合并为一个对比文件。
"""
import json
import os


def load_ground_truth(path, parsed_path):
    """从 fullfact_with_reasoning.jsonl 和 parsed_full.jsonl 加载 ground truth"""
    gt_by_id = {}
    gt_by_claim = {}

    # 先从 fullfact_with_reasoning.jsonl 加载（高优先级）
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            claim_id = item.get('claim_id', '')
            claim = item.get('claim', '').strip()
            entry = {
                'label': item.get('label', ''),
                'answer': item.get('answer', ''),
            }
            gt_by_id[claim_id] = entry
            gt_by_claim[claim.lower()] = entry

    # 再从 parsed_full.jsonl 补充（不覆盖已有的）
    with open(parsed_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            claim_id = item.get('claim_id', '')
            claim = item.get('claim', '').strip()
            if claim_id not in gt_by_id and claim.lower() not in gt_by_claim:
                entry = {
                    'label': item.get('claim_label', ''),
                    'answer': f"{item.get('claim_label', '')}. {item.get('justification', '')}",
                }
                gt_by_id[claim_id] = entry
                gt_by_claim[claim.lower()] = entry

    return gt_by_id, gt_by_claim


def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'inference_results')
    gt_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'fullfact_dataset', 'fullfact_with_reasoning.jsonl')
    parsed_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'fullfact_dataset', 'parsed_full.jsonl')

    with_ctx_path = os.path.join(base_dir, 'inference_with_context_with_context.json')
    without_ctx_path = os.path.join(base_dir, 'inference_with_context_without_context.json')

    # 加载 ground truth
    gt_by_id, gt_by_claim = load_ground_truth(gt_path, parsed_path)
    print(f"Loaded {len(gt_by_id)} ground truth entries")

    with open(with_ctx_path, 'r', encoding='utf-8') as f:
        with_ctx_data = json.load(f)

    with open(without_ctx_path, 'r', encoding='utf-8') as f:
        without_ctx_data = json.load(f)

    # 用 id 做 key，索引 without_context 的 prediction
    without_ctx_map = {item['id']: item['prediction'] for item in without_ctx_data}

    comparison = []
    matched_gt = 0
    for item in with_ctx_data:
        item_id = item.get('id', '')
        claim = item.get('claim', '')

        # 匹配 ground truth：先按 id，再按 claim 文本精确匹配
        gt = gt_by_id.get(item_id) or gt_by_claim.get(claim.strip().lower(), {})
        ground_truth = gt.get('answer', '(not found in dataset)')
        label = gt.get('label', '')
        if gt:
            matched_gt += 1

        entry = {
            'id': item_id,
            'claim': claim,
            'label': label,
            'ground_truth': ground_truth,
            'prediction_with_context': item.get('prediction', ''),
            'prediction_without_context': without_ctx_map.get(item_id, '(not found)'),
            'num_sources': item.get('num_sources', 0),
        }
        comparison.append(entry)

    print(f"Matched ground truth for {matched_gt}/{len(with_ctx_data)} samples")

    # 保存 JSON
    out_json = os.path.join(base_dir, 'lora_prediction_comparison.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"JSON saved: {out_json}  ({len(comparison)} samples)")

    # 生成易读文本版
    out_txt = os.path.join(base_dir, 'lora_prediction_comparison.txt')
    with open(out_txt, 'w', encoding='utf-8') as f:
        for i, entry in enumerate(comparison, 1):
            f.write(f"{'='*80}\n")
            f.write(f"[{i}] CLAIM: {entry['claim']}\n")
            f.write(f"    Label: {entry['label']}  |  Sources: {entry['num_sources']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"GROUND TRUTH:\n{entry['ground_truth']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"PREDICTION (WITH context, LoRA):\n{entry['prediction_with_context']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"PREDICTION (WITHOUT context, LoRA):\n{entry['prediction_without_context']}\n")
            f.write(f"\n")
    print(f"TXT saved:  {out_txt}")


if __name__ == '__main__':
    main()
