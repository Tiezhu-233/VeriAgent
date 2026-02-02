# import json
# import os
# import random
# from tqdm import tqdm
# from sklearn.model_selection import train_test_split
#
# # ================= 配置项 =================
# # 输入文件：由上一步 (LLM Reasoning) 生成的文件
# INPUT_FILE = "data/fullfact_dataset/fullfact_with_reasoning.jsonl"
#
# # 输出目录
# OUTPUT_DIR = "./data_qwen"
# os.makedirs(OUTPUT_DIR, exist_ok=True)
#
# # 划分比例
# VAL_SIZE = 0.1
# TEST_SIZE = 0.1
# SEED = 42
#
#
# def format_for_qwen_vl(item):
#     """转换单条数据为 Qwen 格式 (Clean Version)"""
#     image_path = item.get("image")
#     instruction = item.get("instruction", "")
#     answer = item.get("answer", "")
#
#     # 1. 严格过滤无效数据
#     if not image_path or not answer:
#         return None
#
#     if str(image_path).strip() == "":
#         return None
#
#     # 2. 路径修复
#     image_path = image_path.replace("\\", "/")
#     if image_path.startswith("./data"):
#         image_path = image_path.replace("./data", "../data")
#
#     # 3. 构造干净的 User Content (不含 null)
#     user_content = []
#
#     # 添加图片部分 (仅包含 type 和 image)
#     user_content.append({
#         "type": "image",
#         "image": image_path
#     })
#
#     # 添加文本部分 (仅包含 type 和 text)
#     user_content.append({
#         "type": "text",
#         "text": instruction
#     })
#
#     # 4. 构造干净的 Assistant Content
#     assistant_content = [{
#         "type": "text",
#         "text": answer
#     }]
#
#     # 5. 组合
#     conversation = [
#         {
#             "role": "user",
#             "content": user_content
#         },
#         {
#             "role": "assistant",
#             "content": assistant_content
#         },
#     ]
#
#     return {"messages": conversation}
#
#
# def main():
#     if not os.path.exists(INPUT_FILE):
#         print(f"❌ 输入文件不存在: {INPUT_FILE}")
#         return
#
#     print(f"📖 读取数据: {INPUT_FILE}")
#     data = []
#     with open(INPUT_FILE, "r", encoding="utf-8") as f:
#         for line in f:
#             try:
#                 item = json.loads(line)
#                 formatted = format_for_qwen_vl(item)
#                 if formatted:
#                     data.append(formatted)
#             except json.JSONDecodeError:
#                 pass
#
#     print(f"✅ 有效数据条数: {len(data)}")
#
#     # 划分数据集
#     train_data, temp_data = train_test_split(data, test_size=(VAL_SIZE + TEST_SIZE), random_state=SEED)
#     val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=SEED)
#
#     # 保存
#     def save_json(data_list, filename):
#         path = os.path.join(OUTPUT_DIR, filename)
#         with open(path, "w", encoding="utf-8") as f:
#             json.dump(data_list, f, indent=2, ensure_ascii=False)
#         print(f"💾 已保存 {filename}: {len(data_list)} 条 -> {path}")
#
#     save_json(train_data, "train_qwen.json")
#     save_json(val_data, "val_qwen.json")
#     save_json(test_data, "test_qwen.json")
#
#
# if __name__ == "__main__":
#     main()
import json
import os
import sys
import ast
from sklearn.model_selection import train_test_split

# 添加项目根目录到 sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 尝试加载配置，失败则使用默认
try:
    from src.utils.config_loader import load_config

    CFG = load_config()
    INPUT_FILE = CFG['paths']['llm_processed_dataset']
    SPLIT_RATIO = CFG['processing']['split_ratio']
    SEED = CFG['train']['seed']
except:
    print("⚠️ Config load failed, using default paths.")
    INPUT_FILE = "data/fullfact_dataset/fullfact_with_reasoning.jsonl"
    SPLIT_RATIO = {'val': 0.1, 'test': 0.1}
    SEED = 42

OUTPUT_DIR = "./data_qwen"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def clean_answer_format(raw_answer):
    """
    将 "True. ['Reason 1', 'Reason 2']" 转换为自然文本
    """
    if not raw_answer:
        return ""

    raw_answer = raw_answer.strip()

    # 检查是否包含列表结构
    if "[" in raw_answer and "]" in raw_answer:
        try:
            # 1. 分离 Verdict (True/False) 和 List
            # 找到第一个 [ 的位置
            list_start_index = raw_answer.find("[")
            verdict_part = raw_answer[:list_start_index].strip()

            # 提取列表字符串
            list_str = raw_answer[list_start_index:]

            # 2. 安全解析 Python 列表字符串
            reasoning_list = ast.literal_eval(list_str)

            if isinstance(reasoning_list, list):
                # 3. 转换为自然文本
                # 策略: 用空格连接，形成通顺的段落
                # 或者: "\n- " + "\n- ".join(reasoning_list) 做成列表

                # 这里我们选择【自然段落】，这对模型最友好，不容易死循环
                clean_reasoning = " ".join(reasoning_list)

                # 组合: "True. Reason 1. Reason 2."
                return f"{verdict_part} {clean_reasoning}"

        except (ValueError, SyntaxError):
            # 如果解析失败，说明不是标准的 Python List，按原样返回或简单处理
            pass

    return raw_answer


def format_for_qwen_vl(item):
    """
    转换单条数据为 Qwen 格式 (Strict Clean Version)
    """
    image_path = item.get("image")
    instruction = item.get("instruction", "")
    raw_answer = item.get("answer", "")

    # 1. 基础过滤
    if not image_path or not raw_answer:
        return None

    if str(image_path).strip() == "":
        return None

    # ============== 核心修改：清洗 Answer ==============
    clean_answer = clean_answer_format(raw_answer)
    # ===================================================

    # 2. 路径修复
    image_path = image_path.replace("\\", "/")
    if image_path.startswith("./data"):
        image_path = image_path.replace("./data", "../data")

    # 3. 构造 User Content
    user_content = []
    user_content.append({"type": "image", "image": image_path})
    user_content.append({"type": "text", "text": instruction})

    # 4. 构造 Assistant Content (使用清洗后的文本)
    assistant_content = [{"type": "text", "text": clean_answer}]

    conversation = [
        {
            "role": "user",
            "content": user_content
        },
        {
            "role": "assistant",
            "content": assistant_content
        },
    ]

    return {"messages": conversation}


def main():
    print(f"📖 Reading raw data from: {INPUT_FILE}")
    data = []

    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: Input file not found: {INPUT_FILE}")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
                formatted = format_for_qwen_vl(item)
                if formatted:
                    data.append(formatted)
            except json.JSONDecodeError:
                pass

    print(f"✅ Processed {len(data)} valid entries.")

    # 数据划分
    test_val_ratio = SPLIT_RATIO['val'] + SPLIT_RATIO['test']
    train_data, temp_data = train_test_split(data, test_size=test_val_ratio, random_state=SEED)
    val_relative = SPLIT_RATIO['val'] / test_val_ratio
    val_data, test_data = train_test_split(temp_data, train_size=val_relative, random_state=SEED)

    # 平衡训练集 (True/False 1:1)
    # ------------------------------------------------------
    print("⚖️ Balancing Training Data...")
    true_samples = [x for x in train_data if x['messages'][1]['content'][0]['text'].lower().startswith('true')]
    false_samples = [x for x in train_data if x['messages'][1]['content'][0]['text'].lower().startswith('false')]

    min_len = min(len(true_samples), len(false_samples))
    if min_len > 0:
        import random
        random.shuffle(true_samples)
        random.shuffle(false_samples)
        train_data_balanced = true_samples[:min_len] + false_samples[:min_len]
        random.shuffle(train_data_balanced)
        print(f"   Balanced Train Size: {len(train_data_balanced)} (Original: {len(train_data)})")
    else:
        train_data_balanced = train_data
        print("   ⚠️ Warning: Could not balance data (one class is empty?)")

    # ------------------------------------------------------

    # 保存
    def save_json(data_list, filename):
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data_list, f, indent=2, ensure_ascii=False)
        print(f"💾 Saved {filename}: {len(data_list)} items")

    # 使用 _clean 后缀
    save_json(train_data_balanced, "train_qwen.json")
    save_json(val_data, "val_qwen.json")
    save_json(test_data, "test_qwen.json")


if __name__ == "__main__":
    main()