import json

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
                    print("Skipping:", block[:120])
                else:
                    raw = data.get("claim_label") or data.get("verdict_text", "")
                    data["binary_label"] = normalize_to_binary(raw)
                    fout.write(json.dumps(data, ensure_ascii=False) + "\n")

                buffer = []  # reset

    fout.close()
    print("Saved →", out_path)


if __name__ == "__main__":
    parse_multiline_json(
        "../../data/fullfact_dataset/economy_dataset/fullfact_data.jsonl",
        "fullfact_dataset/fullfact_data_binary.jsonl"
    )
