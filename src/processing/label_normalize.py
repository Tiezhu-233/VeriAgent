# import json
#
# def normalize_to_binary(label: str) -> str:
#     if not label:
#         return "False"
#
#     s = label.strip().lower()
#
#     if any(k in s for k in [
#         "true", "correct", "accurate", "mostly true", "supported"
#     ]) and "not true" not in s and "untrue" not in s:
#         return "True"
#
#     if any(k in s for k in [
#         "false", "incorrect", "misleading", "unsupported",
#         "unproven", "no evidence", "context", "partly", "half", "mixture"
#     ]):
#         return "False"
#
#     if s.startswith("true"):
#         return "True"
#     if s.startswith("false"):
#         return "False"
#     return "False"
#
#
# def parse_multiline_json(in_path, out_path):
#     fout = open(out_path, "w", encoding="utf-8")
#
#     with open(in_path, "r", encoding="utf-8") as fin:
#         buffer = []
#         brace_count = 0
#
#         for line in fin:
#             if "INFO - Saved" in line or line.strip().startswith("//"):
#                 continue
#
#             if "{" in line:
#                 brace_count += line.count("{")
#             if "}" in line:
#                 brace_count += -line.count("}")
#
#             buffer.append(line)
#
#             # JSON 对象结束
#             if brace_count == 0 and buffer:
#                 block = "".join(buffer).strip()
#                 try:
#                     data = json.loads(block)
#                 except Exception:
#                     print("Skipping:", block[:120])
#                 else:
#                     raw = data.get("claim_label") or data.get("verdict_text", "")
#                     data["binary_label"] = normalize_to_binary(raw)
#                     fout.write(json.dumps(data, ensure_ascii=False) + "\n")
#
#                 buffer = []  # reset
#
#     fout.close()
#     print("Saved →", out_path)
#
#
# if __name__ == "__main__":
#     parse_multiline_json(
#         "../../data/fullfact_dataset/economy_dataset/fullfact_data.jsonl",
#         "fullfact_dataset/fullfact_data_binary.jsonl"
#     )
import json
import os
import logging
from src.utils.config_loader import load_config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def normalize_to_binary(label: str) -> str:
    if not label:
        return "False"

    s = label.strip().lower()

    if any(k in s for k in [
        "true", "correct", "accurate", "mostly true", "supported"
    ]) and "not true" not in s and "untrue" not in s:
        return "True"

    if any(k in s for k in [
        "false", "incorrect", "misleading", "unsupported",
        "unproven", "no evidence", "context", "partly", "half", "mixture"
    ]):
        return "False"

    if s.startswith("true"):
        return "True"
    if s.startswith("false"):
        return "False"
    return "False"


def parse_multiline_json(in_path, out_path):
    if not os.path.exists(in_path):
        logging.error(f"Input file not found: {in_path}")
        return

    # 确保输出目录存在
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    logging.info(f"Reading from: {in_path}")
    logging.info(f"Writing to: {out_path}")

    count = 0
    fout = open(out_path, "w", encoding="utf-8")

    with open(in_path, "r", encoding="utf-8") as fin:
        buffer = []
        brace_count = 0

        for line in fin:
            if "INFO - Saved" in line or line.strip().startswith("//"):
                continue

            if "{" in line:
                brace_count += line.count("{")
            if "}" in line:
                brace_count += -line.count("}")

            buffer.append(line)

            # JSON 对象结束
            if brace_count == 0 and buffer:
                block = "".join(buffer).strip()
                try:
                    data = json.loads(block)
                except Exception:
                    logging.warning(f"Skipping bad JSON block: {block[:50]}...")
                else:
                    # 提取原始标签
                    raw = data.get("claim_label") or data.get("verdict_text", "")
                    # 生成二分类标签
                    data["binary_label"] = normalize_to_binary(raw)

                    fout.write(json.dumps(data, ensure_ascii=False) + "\n")
                    count += 1

                buffer = []  # reset

    fout.close()
    logging.info(f"✅ Processed {count} items. Saved to {out_path}")


def main():
    # 1. 加载配置
    try:
        cfg = load_config()
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        return

    # 2. 获取路径
    # raw_dataset: 原始的 jsonl 文件 (可能包含多行 JSON)
    in_path = cfg['paths']['processed_dataset']

    # processed_dataset: 清洗后标准的 jsonl 文件 (输出目标)
    out_path = cfg['paths']['label_processed_dataset']

    # 3. 执行处理
    parse_multiline_json(in_path, out_path)


if __name__ == "__main__":
    main()