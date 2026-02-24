"""
从 base_model_inference_with_context.json 和 base_model_inference_without_context.json
提取 prediction，与 claim、ground_truth 合并为一个对比文件。
"""
import json
import os

def main():
    base_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'inference_results')
    
    with_ctx_path = os.path.join(base_dir, 'base_model_inference_with_context.json')
    without_ctx_path = os.path.join(base_dir, 'base_model_inference_without_context.json')
    
    with open(with_ctx_path, 'r', encoding='utf-8') as f:
        with_ctx_data = json.load(f)
    
    with open(without_ctx_path, 'r', encoding='utf-8') as f:
        without_ctx_data = json.load(f)
    
    # 用 claim 做 key，索引 without_context 的 prediction
    without_ctx_map = {item['claim']: item['prediction'] for item in without_ctx_data}
    
    comparison = []
    for item in with_ctx_data:
        claim = item['claim']
        entry = {
            'claim': claim,
            'ground_truth': item.get('ground_truth', ''),
            'prediction_with_context': item.get('prediction', ''),
            'prediction_without_context': without_ctx_map.get(claim, '(not found)'),
            'num_sources': item.get('num_sources', 0),
            'has_context': item.get('has_context', False),
        }
        comparison.append(entry)
    
    # 保存 JSON
    out_json = os.path.join(base_dir, 'prediction_comparison.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, indent=2, ensure_ascii=False)
    print(f"JSON saved: {out_json}  ({len(comparison)} samples)")
    
    # 同时生成一份易读的文本版
    out_txt = os.path.join(base_dir, 'prediction_comparison.txt')
    with open(out_txt, 'w', encoding='utf-8') as f:
        for i, entry in enumerate(comparison, 1):
            f.write(f"{'='*80}\n")
            f.write(f"[{i}] CLAIM: {entry['claim']}\n")
            f.write(f"    Sources matched: {entry['num_sources']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"GROUND TRUTH:\n{entry['ground_truth']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"PREDICTION (WITH context):\n{entry['prediction_with_context']}\n")
            f.write(f"{'-'*80}\n")
            f.write(f"PREDICTION (WITHOUT context):\n{entry['prediction_without_context']}\n")
            f.write(f"\n")
    print(f"TXT saved:  {out_txt}")


if __name__ == '__main__':
    main()
