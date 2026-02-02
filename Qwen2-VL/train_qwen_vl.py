import torch
import os
import json
from dataclasses import dataclass, field
from typing import List, Optional
from datasets import load_dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info

# ================= 配置 =================
MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"  # 或 "Qwen/Qwen2-VL-7B-Instruct" (根据显存选择)
DATA_PATH = "./data_qwen/train_qwen.json"
OUTPUT_DIR = "./output_qwen_lora"
MAX_LENGTH = 1024

# QLoRA 配置 (4-bit)
USE_4BIT = True

import os

def sanitize_messages(messages, base_dir):
    """把 datasets 读出来的 messages 重建成 Qwen2-VL 需要的最小结构，避免 image/text 的 null 字段干扰"""
    out = []
    for m in messages:
        new_m = {"role": m["role"], "content": []}
        content = m.get("content", [])
        if not isinstance(content, list):
            content = []

        for item in content:
            t = item.get("type")

            if t == "image":
                img = item.get("image", None)
                if not img or (isinstance(img, str) and img.strip() == ""):
                    return None  # 缺图，判定无效样本

                # 相对路径 -> 绝对 file://，避免依赖运行目录
                if isinstance(img, str) and not img.startswith(("http://", "https://", "data:image", "file://")):
                    abs_path = os.path.abspath(os.path.join(base_dir, img))
                    img = "file://" + abs_path

                new_m["content"].append({"type": "image", "image": img})

            elif t == "text":
                txt = item.get("text", None)
                if txt is None:
                    return None
                new_m["content"].append({"type": "text", "text": txt})

            else:
                # 其它类型（视频等）按需扩展
                pass

        out.append(new_m)
    return out

def load_data(processor):
    dataset = load_dataset("json", data_files=DATA_PATH, split="train")
    base_dir = os.path.dirname(os.path.abspath(DATA_PATH))

    def collate_fn(examples):
        cleaned = []
        for ex in examples:
            cm = sanitize_messages(ex["messages"], base_dir)
            if cm is not None:
                cleaned.append(cm)

        if len(cleaned) == 0:
            raise ValueError("All samples in this batch are invalid after sanitization.")

        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
            for m in cleaned
        ]

        image_inputs, video_inputs = process_vision_info(cleaned)

        inputs = processor(
            text=texts,
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

    return dataset, collate_fn



def main():
    print(f"🚀 Loading model: {MODEL_ID}")

    # 1. 加载 Processor
    processor = Qwen2VLProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 256, max_pixels=1280 * 1280)

    # 2. 加载模型 (支持 QLoRA 4bit)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        #attn_implementation="flash_attention_2" if torch.cuda.is_available() else "eager",
        device_map="auto",
        quantization_config={
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.bfloat16,
        } if USE_4BIT else None
    )

    # 准备 QLoRA
    if USE_4BIT:
        model = prepare_model_for_kbit_training(model)

    # 3. 配置 LoRA
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. 加载数据
    train_dataset, collate_fn = load_data(processor)

    # 5. 训练参数
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,  # 显存不足可改为 1
        gradient_accumulation_steps=8,
        num_train_epochs=2,
        learning_rate=1e-4,
        report_to="wandb",  # <--- 开启 W&B 报告
        run_name="qwen-vl-optimized-v1",  # <--- 给这次训练起个名字
        logging_steps=1,  # <--- 设为 1，这样每一个 Step 都会画点，曲线最平滑
        save_steps="epoch",
        fp16=False,
        bf16=True,  # 强烈建议使用 bf16
        logging_dir="./logs",
        remove_unused_columns=False,  # 必须设为 False，否则 collate_fn 会报错
        dataloader_pin_memory=False,
    )

    # 6. 开始训练
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        data_collator=collate_fn,
    )


    print("🔥 Start Training...")
    trainer.train()

    # 保存模型
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"✅ Training finished. Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()