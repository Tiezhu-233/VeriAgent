# import json
# import openai
# from tqdm import tqdm
# from src.processing.parse_fullfact_jsonl import parse_multiline_json
# import os
# from dotenv import load_dotenv # 需要 pip install python-dotenv
#
# load_dotenv() # 加载 .env 文件
# # ----------------------------
# # 1. 配置
# # ----------------------------
# api_key = os.getenv("OPENAI_API_KEY")
# MODEL_NAME = "gpt-4o-mini"
#
# # ----------------------------
# # 2. Prompt 模板
# # ----------------------------
# PROMPT_TEMPLATE = """
# You are a fact-checking assistant.
#
# Extract 3–6 Core Reasoning Sentences** from the justification text.
#
# Requirements:
# - Keep only factual reasoning that supports why the claim is true/false.
# - Remove irrelevant sentences (ads, newsletters, warnings, boilerplate text).
# - Keep evidence from gov.uk, Hansard, official public records, data sources, etc.
# - Keep clues about AI-generated audio, mismatched footage, or data inconsistencies.
# - Each sentence must be concise.
#
# Output strictly as a JSON array of strings.
#
# JUSTIFICATION:
# {content}
# """
#
# # ----------------------------
# # 3. LLM 抽取函数
# # ----------------------------
# def extract_core_reasoning_llm(justification: str):
#     prompt = PROMPT_TEMPLATE.format(content=justification)
#
#     try:
#         resp = openai.chat.completions.create(
#             model=MODEL_NAME,
#             messages=[{"role": "user", "content": prompt}],
#             temperature=0.2,
#         )
#
#         # ✔ 新 SDK 正确提取方式
#         raw = resp.choices[0].message.content.strip()
#
#         # 如果模型未生成 JSON → 自动修复
#         if not raw.startswith("["):
#             raw = f"[{json.dumps(raw)}]"
#
#         try:
#             core = json.loads(raw)
#             if isinstance(core, list):
#                 return core
#             else:
#                 return []
#         except:
#             return []
#
#     except Exception as e:
#         print("LLM 调用失败：", e)
#         return []
#
# # ----------------------------
# # 4. 主处理流程
# # ----------------------------
# def process_file(input_path, output_path):
#
#     print("Loading:", input_path)
#     dataset = parse_multiline_json(input_path)
#     print("Loaded records:", len(dataset))
#
#     out = []
#
#     for item in tqdm(dataset):
#
#         justification = item.get("justification", "")
#         claim = item.get("claim", "")
#         binary = item.get("binary_label", "")
#
#         core = extract_core_reasoning_llm(justification)
#
#         out_item = {
#             "claim_id": item.get("claim_id"),
#             "image": item["image_data"][0].get("blurred_image")
#                      if item.get("image_data") else None,
#             "instruction": f"Claim: {claim}\nDetermine the truthfulness and explain briefly.",
#             "answer": f"{binary}. {core}",
#         }
#
#         out.append(out_item)
#
#     # 写 JSONL
#     with open(output_path, "w", encoding="utf-8") as f:
#         for x in out:
#             f.write(json.dumps(x, ensure_ascii=False) + "\n")
#
#     print("Saved:", output_path)
#
#
# # ----------------------------
# # 5. 执行入口
# # ----------------------------
# if __name__ == "__main__":
#     process_file(
#         "../../data/fullfact_dataset/economy_dataset/fullfact_data_blurred.jsonl",
#         "fullfact_dataset/fullfact_with_reasoning.jsonl"
#     )
import json
import openai
import os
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
PROVIDER = llm_cfg.get('provider', 'openai')

# 获取 API Key
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    logging.warning("⚠️ OPENAI_API_KEY not found in environment variables.")

# 初始化 OpenAI 客户端 (适配新版 SDK)
client = openai.OpenAI(api_key=api_key)

# ----------------------------
# 2. Prompt 模板
# ----------------------------
PROMPT_TEMPLATE = """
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


# ----------------------------
# 3. LLM 抽取函数
# ----------------------------
def extract_core_reasoning_llm(justification: str):
    prompt = PROMPT_TEMPLATE.format(content=justification)

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
        )

        # ✔ 新 SDK 正确提取方式
        raw = resp.choices[0].message.content.strip()

        # 去除可能的 Markdown 代码块标记 ```json ... ```
        if raw.startswith("```"):
            raw = raw.replace("```json", "").replace("```", "").strip()

        # 如果模型未生成 JSON → 自动修复
        if not raw.startswith("["):
            # 尝试寻找数组部分
            start = raw.find("[")
            end = raw.rfind("]")
            if start != -1 and end != -1:
                raw = raw[start:end + 1]
            else:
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
        logging.error(f"LLM 调用失败：{e}")
        return []


# ----------------------------
# 4. 主处理流程
# ----------------------------
def process_file(input_path, output_path):
    if not os.path.exists(input_path):
        logging.error(f"Input file not found: {input_path}")
        return

    logging.info(f"Loading data from: {input_path}")
    logging.info(f"Using Model: {MODEL_NAME}, Temp: {TEMPERATURE}")

    dataset = parse_multiline_json(input_path)
    logging.info(f"Loaded records: {len(dataset)}")

    out = []

    for item in tqdm(dataset, desc="Extracting Reasoning"):
        justification = item.get("justification", "")
        claim = item.get("claim", "")
        binary = item.get("binary_label", "")

        # 调用 LLM 提取核心理由
        core = extract_core_reasoning_llm(justification)

        # 构造输出 Item
        # 注意：这里依赖 item["image_data"] 存在且包含 blurred_image
        # 如果上一步没有生成 blurred_image，这里可能为 None
        image_path = None
        if item.get("image_data") and len(item["image_data"]) > 0:
            image_path = item["image_data"][0].get("blurred_image")
            # 如果没有 blurred_image 字段，回退到 safe rename 后的 raw 路径或其他逻辑
            # 但通常我们希望这是经过 image_process 后的结果

        out_item = {
            "claim_id": item.get("claim_id"),
            "image": image_path,
            "instruction": f"Claim: {claim}\nDetermine the truthfulness and explain briefly.",
            "answer": f"{binary}. {core}",
            "core_reasoning": core  # 保留原始数组以便后续分析
        }

        out.append(out_item)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 写 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    logging.info(f"Saved processed data to: {output_path}")


# ----------------------------
# 5. 执行入口
# ----------------------------
def main():
    # 使用 config.yaml 中的路径
    # 或者手动修改下面的 input_path
    # 优先使用 config 中定义的 input
    input_path = cfg['paths'].get('image_processed_dataset')

    # 如果 config 指向的文件不存在，或者你想使用上一步生成的特定文件
    # 这里做一个简单的 fallback 检查，或者你可以直接使用上一步生成的 "full_fact_image_filtered.jsonl"
    # 为了符合 "config.yaml 格式" 的要求，默认读取 config，但也允许为了连贯性做调整：

    # 假设上一步生成的 image filtered 文件位于 processed_dataset 同级目录
    processed_dir = os.path.dirname(cfg['paths']['processed_dataset'])
    potential_input = os.path.join(processed_dir, "full_fact_image_filtered.jsonl")

    if os.path.exists(potential_input):
        logging.info(f"Found image-filtered dataset, using: {potential_input}")
        input_path = potential_input
    elif not input_path or not os.path.exists(input_path):
        logging.warning(f"Configured dataset {input_path} not found. Please check config.yaml.")
        # 此时可以报错退出，或者指定默认值

    # 输出文件路径：保存到同一目录下，后缀加 _with_reasoning
    if input_path:
        base, ext = os.path.splitext(input_path)
        output_path = f"fullfact_with_reasoning{ext}"

        process_file(input_path, output_path)
    else:
        logging.error("No valid input path found.")

if __name__ == "__main__":
    main()