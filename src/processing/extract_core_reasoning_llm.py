import json
import openai
import os
import time
from tqdm import tqdm
from dotenv import load_dotenv
from src.processing.parse_fullfact_jsonl import parse_multiline_json
from src.utils.config_loader import load_config
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

load_dotenv()  # 加载 .env 文件

# ----------------------------
# 1. 加载配置
# ----------------------------
cfg = load_config()

# 获取 LLM 配置
llm_cfg = cfg['processing']['llm_reasoning']
MODEL_NAME = llm_cfg.get('model_name', 'gpt-4o-mini')
TEMPERATURE = llm_cfg.get('temperature', 0.2)
MAX_TOKENS = llm_cfg.get('max_tokens', 512)

# 获取 API Key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    logging.warning("⚠️ OPENAI_API_KEY not found in environment variables.")

# 初始化 OpenAI 客户端
client = openai.OpenAI(api_key=api_key)

# ----------------------------
# 2. Prompt 模板
# ----------------------------

# 理由提取 Prompt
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
        resp = client.chat.completions.create(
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
                raw = raw[start:end + 1]
            else:
                raw = f"[{json.dumps(raw)}]"

        return json.loads(raw)
    except Exception as e:
        logging.error(f"Reasoning Extraction Failed: {e}")
        return []


def determine_label_llm(claim: str, justification: str):
    """根据 Justification 修正 Unknown 标签 (返回 str)"""
    prompt = PROMPT_LABEL_TEMPLATE.format(claim=claim, justification=justification)
    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
            temperature=0.0,  # 分类任务使用 0 温度
        )
        label = resp.choices[0].message.content.strip().replace(".", "")

        # 规范化返回结果
        if "true" in label.lower():
            return "True"
        if "false" in label.lower():
            return "False"
        return "unknown"
    except Exception as e:
        logging.error(f"Label Determination Failed: {e}")
        return "unknown"


# ----------------------------
# 4. 主处理流程
# ----------------------------
def process_file(input_path, output_path):
    if not os.path.exists(input_path):
        logging.error(f"Input file not found: {input_path}")
        return

    logging.info(f"Loading data from: {input_path}")
    dataset = parse_multiline_json(input_path)
    #dataset = dataset[:10]  # 测试时只处理前 10 条
    logging.info(f"Total records loaded: {len(dataset)}")

    out = []
    fixed_count = 0

    # 进度条
    for item in tqdm(dataset, desc="LLM Processing"):
        justification = item.get("justification", "")
        claim = item.get("claim", "")
        binary_label = item.get("binary_label", "unknown")

        # -------------------------------------------------
        # Step 1: 修正 Unknown 标签
        # -------------------------------------------------
        if binary_label.lower() == "unknown":
            # 调用 LLM 判断
            new_label = determine_label_llm(claim, justification)
            if new_label != "unknown":
                binary_label = new_label
                fixed_count += 1
            # 更新 Item 中的标签
            item["binary_label"] = binary_label

        # -------------------------------------------------
        # Step 2: 提取核心理由 (Reasoning)
        # -------------------------------------------------
        # 如果已经有推理且不为空，可以选择跳过，这里默认重新提取或覆盖
        core = extract_core_reasoning_llm(justification)

        # -------------------------------------------------
        # Step 3: 构造最终输出
        # -------------------------------------------------
        image_path = None
        if item.get("image_data") and len(item["image_data"]) > 0:
            image_path = item["image_data"][0].get("blurred_image")

        out_item = {
            "claim_id": item.get("claim_id"),
            "image": image_path,
            "claim": claim,
            "label": binary_label,
            "instruction": f"Claim: {claim}\nDetermine the truthfulness and explain briefly.",
            "answer": f"{binary_label}. {core}",
        }

        out.append(out_item)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 写 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    logging.info(f"✅ Processing complete.")
    logging.info(f"   Fixed 'unknown' labels: {fixed_count}")
    logging.info(f"   Saved to: {output_path}")


# ----------------------------
# 5. 执行入口
# ----------------------------
def main():
    # 输入: 标签清洗后的数据集 (labeled_processed_full.jsonl)
    input_path = cfg['paths'].get('label_processed_dataset')

    # 输出: 最终带有推理和修正标签的数据集
    output_path = cfg['paths'].get('llm_processed_dataset')

    # 如果配置路径无效，尝试本地回退
    if not input_path or not os.path.exists(input_path):
        fallback = "./data/fullfact_dataset/labeled_processed_full.jsonl"
        if os.path.exists(fallback):
            logging.info(f"Config path invalid, using fallback input: {fallback}")
            input_path = fallback
        else:
            logging.error(f"❌ Input dataset not found: {input_path}")
            return

    process_file(input_path, output_path)


if __name__ == "__main__":
    main()
