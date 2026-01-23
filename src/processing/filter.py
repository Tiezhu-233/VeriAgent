"""过滤 FullFact 数据集，保留 image_data 非空的条目"""
import json

input_path = "../../data/fullfact_dataset/economy_dataset/fullfact_data_binary.jsonl"
output_path = "data/fullfact_dataset/fullfact_data_binary_filtered.jsonl"



def parse_multiline_json_objects(text):
    """把一个大文本拆成多个 JSON 对象（按花括号匹配）"""
    objs = []
    brace_count = 0
    buffer = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        brace_count += line.count("{")
        brace_count -= line.count("}")

        buffer.append(line)

        if brace_count == 0 and buffer:
            block = "\n".join(buffer)
            try:
                obj = json.loads(block)
                objs.append(obj)
            except Exception as e:
                print("解析失败 block:\n", block, "\n错误:", e)
            buffer = []

    return objs


# 读取整个文件
with open(input_path, "r", encoding="utf-8") as f:
    raw_text = f.read()

objs = parse_multiline_json_objects(raw_text)

filtered = []
removed = []

for o in objs:
    img = o.get("image_data")
    if isinstance(img, list) and len(img) > 0:
        filtered.append(o)
    else:
        removed.append(o)

# 写入过滤后的 JSON
with open(output_path, "w", encoding="utf-8") as f:
    for o in filtered:
        f.write(json.dumps(o, ensure_ascii=False, indent=2))
        f.write("\n")

print(f"总共解析到 {len(objs)} 条数据")
print(f"保留 {len(filtered)} 条（image_data 非空）")
print(f"筛掉 {len(removed)} 条（image_data 为空或缺失）")

# 打印被筛掉的 claim_id
print("\n被筛掉的 claim_id 列表：")
for o in removed:
    print(" -", o.get("claim_id", "[无 claim_id]"))

print("\n已输出 →", output_path)
