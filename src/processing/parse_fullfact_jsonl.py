# import json
#
# def parse_multiline_json(in_path):
#     """
#     将 multi-line JSONL 文件解析为 python dict 列表
#     """
#     data_list = []
#     buffer = []
#     brace = 0
#
#     with open(in_path, "r", encoding="utf-8") as fin:
#         for line in fin:
#             if line.strip().startswith("//"):  # 跳过INFO行
#                 continue
#
#             # 统计大括号
#             brace += line.count("{")
#             brace -= line.count("}")
#
#             buffer.append(line)
#
#             # 一个 JSON 对象结束
#             if brace == 0 and buffer:
#                 block = "".join(buffer)
#                 try:
#                     obj = json.loads(block)
#                     data_list.append(obj)
#                 except Exception:
#                     print("Skipping bad JSON block:", block[:120])
#                 buffer = []
#
#     return data_list
#
#
# def save_jsonl(list_obj, out_path):
#     with open(out_path, "w", encoding="utf-8") as fout:
#         for obj in list_obj:
#             fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
#
#
# if __name__ == "__main__":
#     data = parse_multiline_json("fullfact_dataset/fullfact_data_binary_filtered.jsonl")
#     print("Parsed:", len(data))
#     save_jsonl(data, "../../data/fullfact_dataset/economy_dataset/parsed.jsonl")
import json
import os
import logging
from src.utils.config_loader import load_config


def parse_multiline_json(in_path):
    """
    将 multi-line JSONL 文件解析为 python dict 列表
    """
    data_list = []
    buffer = []
    brace = 0

    if not os.path.exists(in_path):
        logging.error(f"Input file not found: {in_path}")
        return []

    logging.info(f"Parsing raw data from: {in_path}")

    with open(in_path, "r", encoding="utf-8") as fin:
        for line in fin:
            if line.strip().startswith("//"):  # 跳过INFO行
                continue

            # 统计大括号
            brace += line.count("{")
            brace -= line.count("}")

            buffer.append(line)

            # 一个 JSON 对象结束
            if brace == 0 and buffer:
                block = "".join(buffer)
                try:
                    obj = json.loads(block)
                    data_list.append(obj)
                except Exception:
                    logging.warning(f"Skipping bad JSON block: {block[:50]}...")
                buffer = []

    return data_list


def save_jsonl(list_obj, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fout:
        for obj in list_obj:
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    logging.info(f"Saved parsed data to: {out_path}")


def main():
    # 加载配置
    cfg = load_config()

    # 获取路径
    raw_path = cfg['paths']['raw_dataset']  # 例如 fullfact_data.jsonl
    parsed_path = cfg['paths']['processed_dataset']  # 例如 parsed.jsonl (或者你自己定义的中间路径)

    # 如果 config 里没有定义 parsed_dataset，我们可以手动基于 raw 生成一个路径
    if not parsed_path:
        parsed_path = raw_path.replace(".jsonl", "_parsed.jsonl")

    # 执行解析
    data = parse_multiline_json(raw_path)
    print(f"✅ Successfully parsed {len(data)} items.")

    save_jsonl(data, parsed_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
