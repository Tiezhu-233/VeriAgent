import json

def parse_multiline_json(in_path):
    """
    将 multi-line JSONL 文件解析为 python dict 列表
    """
    data_list = []
    buffer = []
    brace = 0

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
                    print("Skipping bad JSON block:", block[:120])
                buffer = []

    return data_list


def save_jsonl(list_obj, out_path):
    with open(out_path, "w", encoding="utf-8") as fout:
        for obj in list_obj:
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    data = parse_multiline_json("fullfact_dataset/fullfact_data_binary_filtered.jsonl")
    print("Parsed:", len(data))
    save_jsonl(data, "../../data/fullfact_dataset/parsed.jsonl")
