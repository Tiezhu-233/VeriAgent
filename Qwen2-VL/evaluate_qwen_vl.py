import torch
import json
import os
import gc
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel
import evaluate

# ================= 配置区域 =================
# 1. 模型路径
BASE_MODEL_PATH = "Qwen/Qwen2-VL-7B-Instruct"  # 或者是 2B
LORA_ADAPTER_PATH = "output_qwen_lora_1"  # 微调保存的路径

# 2. 测试集路径 (请确保指向 v3 版本)
TEST_DATA_PATH = "./data_qwen/test_qwen.json"

# 3. 输出结果保存路径
RESULT_SAVE_PATH = "./evaluation_results_2.json"


# ===========================================

def load_data(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def generate_responses(model, processor, data, device):
    model.eval()
    predictions = []
    references = []

    print(f"🚀 Generating responses for {len(data)} samples...")

    # 获取当前脚本所在目录 (即 Qwen2-VL 目录)
    current_dir = os.path.dirname(os.path.abspath(__file__))

    for item in tqdm(data):
        # 1. 提取 Ground Truth
        ground_truth = item["messages"][1]["content"][0]["text"]
        references.append(ground_truth)

        # 2. 准备输入
        messages = [item["messages"][0]]  # User Input

        # ================== 【路径修复逻辑 v2】 ==================
        content_list = messages[0]['content']
        for content in content_list:
            if content['type'] == 'image':
                original_path = content['image']

                # 情况 1: JSON里写的是 "../data/...", 但实际在 "./data/..."
                # 这种情况下，我们需要把 "../" 替换为 "./"
                local_path = original_path.replace("../data", "./data")

                # 情况 2: 或者是直接去掉 "../"
                clean_path = original_path.replace("../", "").replace("./", "")
                abs_local_path = os.path.join(current_dir, clean_path)

                final_path = None

                # 按优先级尝试寻找文件
                if os.path.exists(original_path):
                    final_path = original_path
                elif os.path.exists(local_path):
                    final_path = local_path
                elif os.path.exists(abs_local_path):
                    final_path = abs_local_path
                else:
                    # 最后的挣扎：暴力搜索 data 目录
                    filename = os.path.basename(original_path)
                    # 假设结构是 Qwen2-VL/data/blurred_images_full/文件名
                    fallback_path = os.path.join(current_dir, "data", "blurred_images_full", filename)
                    if os.path.exists(fallback_path):
                        final_path = fallback_path

                if final_path:
                    content['image'] = final_path
                else:
                    print(f"\n⚠️ 严重警告: 找不到图片!")
                    print(f"   原始路径: {original_path}")
                    print(f"   尝试本地: {local_path}")
                    print(f"   尝试绝对: {abs_local_path}")
                    # 这里抛出异常，防止后续报错更难排查
                    raise FileNotFoundError(f"Cannot find image: {original_path}")
        # =========================================================

        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(device)

        # 3. 推理
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                repetition_penalty = 1.2
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        predictions.append(output_text)

    return predictions, references


def compute_metrics(predictions, references):
    # 加载指标
    bleu = evaluate.load("bleu")
    rouge = evaluate.load("rouge")

    # 计算 BLEU
    # BLEU 需要 references 是 list of list
    bleu_results = bleu.compute(predictions=predictions, references=[[r] for r in references])

    # 计算 ROUGE
    rouge_results = rouge.compute(predictions=predictions, references=references)

    return {
        "BLEU": bleu_results["bleu"],
        "ROUGE-1": rouge_results["rouge1"],
        "ROUGE-2": rouge_results["rouge2"],
        "ROUGE-L": rouge_results["rougeL"],
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test_data = load_data(TEST_DATA_PATH)

    # -------------------------------------------------
    # 阶段 1: 评估原模型 (Base Model)
    # -------------------------------------------------
    print("\n🔵 Loading Base Model...")
    processor = Qwen2VLProcessor.from_pretrained(BASE_MODEL_PATH, min_pixels=256 * 256, max_pixels=1280 * 1280)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto"
    )

    base_preds, refs = generate_responses(model, processor, test_data, device)
    base_metrics = compute_metrics(base_preds, refs)

    # 释放显存
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print("✅ Base model evaluation done. Memory cleared.")

    # -------------------------------------------------
    # 阶段 2: 评估微调模型 (Fine-tuned Model)
    # -------------------------------------------------
    print("\n🟣 Loading Fine-tuned Model (LoRA)...")
    # 重新加载 Base
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        BASE_MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto"
    )
    # 加载 LoRA 权重
    model = PeftModel.from_pretrained(model, LORA_ADAPTER_PATH)

    ft_preds, _ = generate_responses(model, processor, test_data, device)
    ft_metrics = compute_metrics(ft_preds, refs)

    # -------------------------------------------------
    # 阶段 3: 展示对比结果
    # -------------------------------------------------
    print("\n" + "=" * 40)
    print("📊 Evaluation Results Comparison")
    print("=" * 40)
    print(f"{'Metric':<15} | {'Base Model':<12} | {'Fine-tuned':<12} | {'Diff':<10}")
    print("-" * 55)

    metrics_keys = ["BLEU", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
    for k in metrics_keys:
        base_v = base_metrics[k]
        ft_v = ft_metrics[k]
        diff = ft_v - base_v
        diff_str = f"{diff:+.4f}"
        print(f"{k:<15} | {base_v:.4f}       | {ft_v:.4f}       | {diff_str}")
    print("=" * 40)

    # 保存详细结果以便查看
    results = []
    for i, item in enumerate(test_data):
        results.append({
            "image": item["messages"][0]["content"][0]["image"],
            "instruction": item["messages"][0]["content"][1]["text"],
            "ground_truth": refs[i],
            "base_prediction": base_preds[i],
            "ft_prediction": ft_preds[i]
        })

    with open(RESULT_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump({"metrics": {"base": base_metrics, "fine_tuned": ft_metrics}, "details": results}, f, indent=2,
                  ensure_ascii=False)

    print(f"\n💾 Detailed results saved to {RESULT_SAVE_PATH}")


if __name__ == "__main__":
    main()