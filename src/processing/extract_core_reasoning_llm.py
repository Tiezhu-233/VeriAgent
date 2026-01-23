import json
import openai
from tqdm import tqdm
from src.utils.parse_fullfact_jsonl import parse_multiline_json

# ----------------------------
# 1. 配置
# ----------------------------
openai.api_key = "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"
MODEL_NAME = "gpt-4o-mini"

# ----------------------------
# 2. Prompt 模板
# ----------------------------
PROMPT_TEMPLATE = """
You are a fact-checking assistant.

Extract **3–6 Core Reasoning Sentences** from the justification text.

Requirements:
- Keep only factual reasoning that supports why the claim is true/false.
- Remove irrelevant sentences (ads, newsletters, warnings, boilerplate text).
- Keep evidence from gov.uk, Hansard, official public records, data sources, etc.
- Keep clues about AI-generated audio, mismatched footage, or data inconsistencies.
- Each sentence must be concise.

Output strictly as a JSON array of strings.

JUSTIFICATION:
{content}
"""

# ----------------------------
# 3. LLM 抽取函数（已修复）
# ----------------------------
def extract_core_reasoning_llm(justification: str):
    prompt = PROMPT_TEMPLATE.format(content=justification)

    try:
        resp = openai.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
        )

        # ✔ 新 SDK 正确提取方式
        raw = resp.choices[0].message.content.strip()

        # 如果模型未生成 JSON → 自动修复
        if not raw.startswith("["):
            raw = f"[{json.dumps(raw)}]"

        try:
            core = json.loads(raw)
            if isinstance(core, list):
                return core
            else:
                return []
        except:
            return []

    except Exception as e:
        print("LLM 调用失败：", e)
        return []

# ----------------------------
# 4. 主处理流程
# ----------------------------
def process_file(input_path, output_path):

    print("Loading:", input_path)
    dataset = parse_multiline_json(input_path)
    print("Loaded records:", len(dataset))

    out = []

    for item in tqdm(dataset):

        justification = item.get("justification", "")
        claim = item.get("claim", "")
        binary = item.get("binary_label", "")

        core = extract_core_reasoning_llm(justification)

        out_item = {
            "claim_id": item.get("claim_id"),
            "image": item["image_data"][0].get("blurred_image")
                     if item.get("image_data") else None,
            "instruction": f"Claim: {claim}\nDetermine the truthfulness and explain briefly.",
            "answer": f"{binary}. {core}",
        }

        out.append(out_item)

    # 写 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    print("Saved:", output_path)


# ----------------------------
# 5. 执行入口
# ----------------------------
if __name__ == "__main__":
    process_file(
        "../../data/fullfact_dataset/fullfact_data_blurred.jsonl",
        "fullfact_dataset/fullfact_with_reasoning.jsonl"
    )
