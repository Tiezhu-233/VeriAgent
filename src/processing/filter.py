# """过滤 FullFact 数据集，保留 image_data 非空的条目"""
# import json
#
# input_path = "../../data/fullfact_dataset/economy_dataset/fullfact_data_binary.jsonl"
# output_path = "data/fullfact_dataset/fullfact_data_binary_filtered.jsonl"
#
#
#
# def parse_multiline_json_objects(text):
#     """把一个大文本拆成多个 JSON 对象（按花括号匹配）"""
#     objs = []
#     brace_count = 0
#     buffer = []
#
#     for line in text.splitlines():
#         stripped = line.strip()
#         if not stripped:
#             continue
#
#         brace_count += line.count("{")
#         brace_count -= line.count("}")
#
#         buffer.append(line)
#
#         if brace_count == 0 and buffer:
#             block = "\n".join(buffer)
#             try:
#                 obj = json.loads(block)
#                 objs.append(obj)
#             except Exception as e:
#                 print("解析失败 block:\n", block, "\n错误:", e)
#             buffer = []
#
#     return objs
#
#
# # 读取整个文件
# with open(input_path, "r", encoding="utf-8") as f:
#     raw_text = f.read()
#
# objs = parse_multiline_json_objects(raw_text)
#
# filtered = []
# removed = []
#
# for o in objs:
#     img = o.get("image_data")
#     if isinstance(img, list) and len(img) > 0:
#         filtered.append(o)
#     else:
#         removed.append(o)
#
# # 写入过滤后的 JSON
# with open(output_path, "w", encoding="utf-8") as f:
#     for o in filtered:
#         f.write(json.dumps(o, ensure_ascii=False, indent=2))
#         f.write("\n")
#
# print(f"总共解析到 {len(objs)} 条数据")
# print(f"保留 {len(filtered)} 条（image_data 非空）")
# print(f"筛掉 {len(removed)} 条（image_data 为空或缺失）")
#
# # 打印被筛掉的 claim_id
# print("\n被筛掉的 claim_id 列表：")
# for o in removed:
#     print(" -", o.get("claim_id", "[无 claim_id]"))
#
# print("\n已输出 →", output_path)

import json
import os
import logging
from src.utils.config_loader import load_config

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def parse_and_filter(in_path, out_path):
    if not os.path.exists(in_path):
        logging.error(f"Input file not found: {in_path}")
        return

    logging.info(f"Reading from: {in_path}")
    logging.info(f"Writing to: {out_path}")

    total_count = 0
    kept_count = 0
    removed_count = 0
    removed_ids = []

    # 确保输出目录存在
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(in_path, "r", encoding="utf-8") as fin, \
            open(out_path, "w", encoding="utf-8") as fout:

        buffer = []
        brace_count = 0

        for line in fin:
            # 跳过空行或注释
            if not line.strip() or line.strip().startswith("//"):
                continue

            brace_count += line.count("{")
            brace_count -= line.count("}")
            buffer.append(line)

            # 当花括号闭合时，视为一个完整的 JSON 对象
            if brace_count == 0 and buffer:
                block = "".join(buffer).strip()
                try:
                    obj = json.loads(block)
                    total_count += 1

                    # === 过滤逻辑 ===
                    img = obj.get("image_data")
                    # 保留条件：image_data 是列表且长度 > 0
                    if isinstance(img, list) and len(img) > 0:
                        fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
                        kept_count += 1
                    else:
                        removed_count += 1
                        removed_ids.append(obj.get("claim_id", "unknown"))

                except json.JSONDecodeError as e:
                    logging.warning(f"JSON decode error: {e}")
                except Exception as e:
                    logging.error(f"Unexpected error: {e}")

                # 清空缓冲区，准备读取下一个对象
                buffer = []

    logging.info("=" * 30)
    logging.info(f"Total processed: {total_count}")
    logging.info(f"Kept (has images): {kept_count}")
    logging.info(f"Removed (no images): {removed_count}")

    if removed_ids:
        # 只打印前10个被筛掉的ID，避免刷屏
        logging.info(f"Example removed IDs: {removed_ids[:10]}...")

    logging.info(f"Filtered file saved to: {out_path}")
    logging.info("=" * 30)


def main():
    # 1. 加载配置
    try:
        cfg = load_config()
    except Exception as e:
        logging.error(f"Failed to load config: {e}")
        return

    # 2. 确定路径
    # 输入：通常是经过 label_normalize 处理后的 parsed 文件
    # 对应 config.yaml 中的 processed_dataset (如 data/fullfact_dataset/parsed_full.jsonl)
    input_path = cfg['paths']['processed_dataset']

    # 输出：自动生成一个 _filtered 的文件名
    # 例如: data/fullfact_dataset/parsed_full_filtered.jsonl
    base, ext = os.path.splitext(input_path)
    output_path = f"{base}_filtered{ext}"

    # 3. 执行过滤
    parse_and_filter(input_path, output_path)


if __name__ == "__main__":
    main()