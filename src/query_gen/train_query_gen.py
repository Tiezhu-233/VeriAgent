import json
import torch
import os
from dataclasses import dataclass, field
from typing import Dict, Optional, List
from torch.utils.data import Dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    TrainingArguments,
    Trainer
)
from peft import LoraConfig, get_peft_model, TaskType
from qwen_vl_utils import process_vision_info

# ================= 配置区域 =================
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DATA_PATH = "query_gen_train_local.json"  # 确保这里是下载了图片后的文件
OUTPUT_DIR = "output_qwen2_vl_query_gen"
MAX_LENGTH = 1024  # 搜索词生成不需要太长
BATCH_SIZE = 4  # 根据显存调整：2B模型在24G显存可开大
GRAD_ACCUMULATION = 4
EPOCHS = 3
LEARNING_RATE = 2e-4


# ===========================================

class Qwen2VLDataset(Dataset):
    def __init__(self, data_path, processor):
        self.data = json.load(open(data_path, "r"))
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 1. 构造标准对话格式
        # 注意：Qwen2-VL 的 processor 需要特定的 list[dict] 结构

        # 提取图片路径列表 (已经在上一步脚本中转为本地路径了)
        image_paths = item.get("image", [])

        # 构造 User Content
        user_content = []

        # 添加图片 (如果有)
        if image_paths:
            for img_path in image_paths:
                # 确保路径存在
                if os.path.exists(img_path):
                    user_content.append({"type": "image", "image": img_path})
                else:
                    print(f"Warning: Image missing {img_path}")

        # 添加文本 (Claim + Instruction)
        # 从原始数据的 conversations 中提取纯文本部分
        # 原始数据格式: conversations[0]['value'] 包含了 "<image>\nClaim: ..."
        raw_user_text = item["conversations"][0]["value"]

        # 清洗掉手动加的 <image> 占位符，因为我们上面用 type: image 显式添加了
        # Qwen2VLProcessor 会自动处理占位符位置
        clean_user_text = raw_user_text.replace("<image>\n", "").replace("<image>", "").strip()
        user_content.append({"type": "text", "text": clean_user_text})

        # 构造 Assistant Content
        assistant_text = item["conversations"][1]["value"]

        messages = [
            {
                "role": "user",
                "content": user_content
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}]
            }
        ]

        # 2. 预处理文本模板
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # 3. 处理视觉信息
        image_inputs, video_inputs = process_vision_info(messages)

        # 4. Tokenization
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        # 5. 构造 Labels (Mask掉 User 部分，只训练 Assistant 部分)
        # 简单粗暴做法：利用 transformers 的 DataCollatorForSeq2Seq 自动处理 padding，
        # 但这里我们需要手动处理 masking，或者利用 apply_chat_template 的特性。
        # 鉴于 Qwen 的模板比较复杂，这里使用简化的 input_ids 作为 labels
        # 并在 DataCollator 中进行处理

        return {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"]
        }


@dataclass
class DataCollatorForQwen2VL:
    """
    自定义 Data Collator，处理变长的图片 Tensor 和 Padding
    """
    processor: Qwen2VLProcessor

    def __call__(self, features):
        input_ids = [f["input_ids"] for f in features]
        attention_mask = [f["attention_mask"] for f in features]
        pixel_values = [f["pixel_values"] for f in features]
        image_grid_thw = [f["image_grid_thw"] for f in features]

        # Padding Text
        batch_input = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.processor.tokenizer.pad_token_id
        )
        batch_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask, batch_first=True, padding_value=0
        )

        # 构造 Labels: 忽略 Pad token (-100)
        labels = batch_input.clone()
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        # 处理 Vision Tensors (拼接)
        # Qwen2-VL 的 pixel_values 是变长的，通常直接 concat 起来，
        # 并通过 image_grid_thw 告诉模型每张图的形状
        if pixel_values[0] is not None:
            batch_pixel_values = torch.cat(pixel_values, dim=0)
            batch_image_grid_thw = torch.cat(image_grid_thw, dim=0)
        else:
            batch_pixel_values = None
            batch_image_grid_thw = None

        return {
            "input_ids": batch_input,
            "attention_mask": batch_mask,
            "labels": labels,
            "pixel_values": batch_pixel_values,
            "image_grid_thw": batch_image_grid_thw
        }


def find_all_linear_names(model):
    """自动查找所有线性层进行 LoRA"""
    cls = torch.nn.Linear
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
    if 'lm_head' in lora_module_names:  # lm_head 也可以微调，看需求
        lora_module_names.remove('lm_head')
    return list(lora_module_names)


def train():
    # 1. 加载 Processor
    processor = Qwen2VLProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 256, max_pixels=1280 * 1280)

    # 2. 加载模型 (BF16 加速)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",  # 如果显卡不支持，改为 "sdpa" 或 None
        device_map="auto"
    )

    # 3. 配置 LoRA
    # Query Generation 是逻辑任务，建议微调 MLP 层 (gate/up/down)
    target_modules = find_all_linear_names(model)
    print(f"🎯 LoRA Target Modules: {target_modules}")

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=target_modules
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. 加载数据
    train_dataset = Qwen2VLDataset(DATA_PATH, processor)
    data_collator = DataCollatorForQwen2VL(processor)

    # 5. 训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUMULATION,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=0.01,
        warmup_ratio=0.03,
        bf16=True,  # 必须开启 BF16
        logging_steps=5,
        save_strategy="epoch",
        report_to="none",  # 或者 "wandb"
        remove_unused_columns=False,  # 关键：Qwen2-VL 有自定义输入字段
        dataloader_pin_memory=False,
    )

    # 6. 开始训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )

    print("🚀 Starting Training...")
    trainer.train()

    # 7. 保存
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print(f"✅ Training Complete! Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    train()