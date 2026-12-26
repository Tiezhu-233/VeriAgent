import json
import logging
from functools import lru_cache

from src.data.labels import normalize_label
from src.processing.parse_fullfact_jsonl import parse_multiline_json, save_jsonl
from src.utils.config_loader import load_config


@lru_cache
def get_client():
    from openai import OpenAI

    return OpenAI()


cfg = load_config()

# 获取 LLM 配置
llm_cfg = cfg["processing"]["llm_reasoning"]
MODEL_NAME = llm_cfg.get("model_name", "gpt-4o-mini")
TEMPERATURE = llm_cfg.get("temperature", 0.2)
MAX_TOKENS = llm_cfg.get("max_tokens", 512)

PROMPT_REASONING_TEMPLATE = """
You are a fact-checking assistant.

Extract 3–6 Core Reasoning Sentences** from the justification text.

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

# 标签判断 Prompt
PROMPT_LABEL_TEMPLATE = """
You are a fact-checking expert. 
Determine the truthfulness of the claim based ONLY on the provided justification text.

Claim: {claim}
Justification: {justification}

Rules:
1. If the justification explicitly confirms the claim is accurate/correct, return "True".
2. If the justification refutes the claim, says it is false, incorrect, misleading, unsupported, or lacks evidence, return "False".
3. If the justification is unrelated, inconclusive, or purely neutral context without a verdict, return "Unknown".

Output ONLY one word: True, False, or Unknown.
"""


# ----------------------------
# 3. LLM 调用函数
# ----------------------------


def extract_core_reasoning_llm(justification: str):
    """提取核心理由 (返回 list)"""
    prompt = PROMPT_REASONING_TEMPLATE.format(content=justification)
    try:
        resp = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
        )
        raw = resp.choices[0].message.content.strip()

        # 清洗 Markdown 标记
        if raw.startswith("```"):
            raw = raw.replace("```json", "").replace("```", "").strip()

        # 简单补全数组括号
        if not raw.startswith("["):
            start = raw.find("[")
            end = raw.rfind("]")
            if start != -1 and end != -1:
                raw = raw[start : end + 1]
            else:
                raw = f"[{json.dumps(raw)}]"

        return json.loads(raw)
    except Exception:
        logging.error("Reasoning extraction failed")
        return []


def determine_label_llm(claim: str, justification: str):
    """根据说明提出候选标签 (返回 str)"""
    prompt = PROMPT_LABEL_TEMPLATE.format(claim=claim, justification=justification)
    try:
        resp = get_client().chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=0.0,  # 分类任务使用 0 温度
        )
        label = resp.choices[0].message.content.strip().replace(".", "")

        return normalize_label(label, annotation=True)
    except Exception:
        logging.error("Label suggestion failed")
        return None


def process_file(input_path, output_path):
    def generate():
        for row in parse_multiline_json(input_path):
            claim = row["claim"]
            text = row.get("justification", "")
            core = extract_core_reasoning_llm(text)
            label = row.get("label", row.get("binary_label"))
            suggestion = (
                determine_label_llm(claim, text)
                if row.get("review_required") or label in (None, "unknown", "Unverifiable")
                else None
            )
            refs = [
                img["blurred_image"]
                for img in row.get("image_data", [])
                if img.get("blurred_image")
            ]
            yield {
                **row,
                "label": label,
                "suggested_label": suggestion,
                "reasoning": core,
                "image_refs": refs or row.get("image_refs", []),
                "instruction": f"Claim: {claim}",
                "answer": f"{label}. {core}" if label else "",
            }

    save_jsonl(generate(), output_path)


def main():
    get_client()
    process_file(cfg["paths"]["label_processed_dataset"], cfg["paths"]["llm_processed_dataset"])


if __name__ == "__main__":
    main()
