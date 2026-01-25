# import json
# import os
# import logging
# from src.utils.config_loader import load_config
#
# # 配置日志
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
#
#
# def normalize_to_binary(label: str) -> str:
#     if not label:
#         return "unknown"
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
#     return "unknown"
#
#
# def parse_multiline_json(in_path, out_path):
#     if not os.path.exists(in_path):
#         logging.error(f"Input file not found: {in_path}")
#         return
#
#     # 确保输出目录存在
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#
#     logging.info(f"Reading from: {in_path}")
#     logging.info(f"Writing to: {out_path}")
#
#     count = 0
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
#                     logging.warning(f"Skipping bad JSON block: {block[:50]}...")
#                 else:
#                     # 提取原始标签
#                     raw = data.get("claim_label") or data.get("verdict_text", "")
#                     # 生成二分类标签
#                     data["binary_label"] = normalize_to_binary(raw)
#
#                     fout.write(json.dumps(data, ensure_ascii=False) + "\n")
#                     count += 1
#
#                 buffer = []  # reset
#
#     fout.close()
#     logging.info(f" Processed {count} items. Saved to {out_path}")
#
#
# def main():
#     # 1. 加载配置
#     try:
#         cfg = load_config()
#     except Exception as e:
#         logging.error(f"Failed to load config: {e}")
#         return
#
#     # 2. 获取路径
#     # raw_dataset: 原始的 jsonl 文件 (可能包含多行 JSON)
#     in_path = cfg['paths']['image_processed_dataset']
#
#     # processed_dataset: 清洗后标准的 jsonl 文件 (输出目标)
#     out_path = cfg['paths']['label_processed_dataset']
#
#     # 3. 执行处理
#     parse_multiline_json(in_path, out_path)
#
#
# if __name__ == "__main__":
#     main()

import json
import os
import logging
from src.utils.config_loader import load_config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def normalize_to_binary(label: str) -> str:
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
        "false", "incorrect", "misleading", "unsupported",
        "unproven", "no evidence", "context", "partly", "half", "mixture",
        "wrong", "fake", "scam", "not real", "not genuine", "doesn't show",
        "not quite", "isn't true", "not true", "untrue", "lie", "manipulated"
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
        "true", "correct", "accurate", "mostly true", "supported",
        "right", "yes", "genuine"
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


def parse_multiline_json(in_path, out_path):
    if not os.path.exists(in_path):
        logging.error(f"Input file not found: {in_path}")
        return

    # 确保输出目录存在
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    logging.info(f"Reading from: {in_path}")
    logging.info(f"Writing to: {out_path}")

    count = 0
    true_count = 0
    false_count = 0
    unknown_count = 0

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
                    # 偶尔可能有坏块，跳过
                    pass
                else:
                    # 提取原始标签
                    raw = data.get("claim_label") or data.get("verdict_text", "")
                    # 生成二分类标签
                    binary = normalize_to_binary(raw)
                    data["binary_label"] = binary

                    # 统计数量
                    if binary == "True":
                        true_count += 1
                    elif binary == "False":
                        false_count += 1
                    else:
                        unknown_count += 1

                    fout.write(json.dumps(data, ensure_ascii=False) + "\n")
                    count += 1

                buffer = []  # reset

    fout.close()

    # 打印统计结果
    logging.info(f"✅ Processed {count} items. Saved to {out_path}")
    if count > 0:
        logging.info("📊 Label Statistics:")
        logging.info(f"   🟢 True:    {true_count:<5} ({(true_count / count) * 100:.1f}%)")
        logging.info(f"   🔴 False:   {false_count:<5} ({(false_count / count) * 100:.1f}%)")
        logging.info(f"   ⚪ Unknown: {unknown_count:<5} ({(unknown_count / count) * 100:.1f}%)")
    else:
        logging.warning("⚠️ No items processed.")


def main():
    # 1. 加载配置
    try:
        cfg = load_config()
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        return

    # 2. 获取路径
    in_path = cfg['paths']['image_processed_dataset']
    out_path = cfg['paths']['label_processed_dataset']

    # 3. 执行处理
    parse_multiline_json(in_path, out_path)


if __name__ == "__main__":
    main()