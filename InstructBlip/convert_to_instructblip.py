import json
from src.processing.parse_fullfact_jsonl import parse_multiline_json

INPUT_JSON = "fullfact_dataset/fullfact_data_blurred.jsonl"
OUTPUT_JSONL = "InstructBlip/instructblip_fullfact.jsonl"


def build_instruction(claim):
    return (
        f"The claim is: \"{claim}\".\n"
        f"Based on the image and text evidence, determine whether this claim is true or false "
        f"and provide a brief explanation."
    )


def build_answer(item):
    label = item.get("binary_label", "")
    verdict = item.get("verdict_text", "").strip()

    if verdict.endswith(".") is False:
        verdict += "."

    return f"{label}. {verdict}"


def convert():
    data = parse_multiline_json(INPUT_JSON)
    print("Loaded entries:", len(data))

    out = []

    for obj in data:
        imgs = obj.get("image_data", [])
        if not imgs:
            continue

        # 使用模糊图
        for im in imgs:
            blur_path = im.get("blurred_image")
            if not blur_path:
                continue

            record = {
                "image": blur_path.replace("\\", "/"),   # Windows → UNIX 格式
                "instruction": build_instruction(obj["claim"]),
                "answer": build_answer(obj)
            }

            out.append(record)

    print("Total instruct records:", len(out))

    # 写 JSONL
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print("Saved →", OUTPUT_JSONL)


if __name__ == "__main__":
    convert()
