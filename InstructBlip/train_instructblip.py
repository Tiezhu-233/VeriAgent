import os
import json
import torch
from PIL import Image
from torch.utils.data import Dataset
from src.utils.config_loader import load_config
from transformers import (
    InstructBlipProcessor,
    InstructBlipForConditionalGeneration,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

# =================配置参数 (替换为 Config)=================
cfg = load_config()

# 1. 路径配置
# 移除 BASE_PATH，直接使用相对路径或 Config 中的绝对路径
TRAIN_PATH = os.path.join(cfg['paths']['instructblip_data_dir'], "train.jsonl")
VAL_PATH = os.path.join(cfg['paths']['instructblip_data_dir'], "val.jsonl")

# 图片根目录通常是 data_root 或者 image_dir 的上级，根据您的 dataset 里的 "image" 字段是相对哪里而言
# 假设 dataset 里的 image 是 "data/blurred_images_economy/xxx.png"，那么 root 应该是 "." (当前项目根目录)
IMAGE_ROOT_PATH = "."

MODEL_ID = cfg['train']['base_model']
OUTPUT_DIR = cfg['paths']['output_dir']

MAX_LENGTH = cfg['processing']['max_text_length']

# =================配置参数=================
# BASE_PATH = "/mnt/scratch/users/sgrma10/tmp/pycharm_project_487"
# TRAIN_PATH = f"{BASE_PATH}/InstructBlip/train.jsonl"
# VAL_PATH = f"{BASE_PATH}/InstructBlip/val.jsonl"
# IMAGE_ROOT_PATH = BASE_PATH
# MODEL_ID = "Salesforce/instructblip-vicuna-7b"
# OUTPUT_DIR = f"{BASE_PATH}/output/instructblip-finetuned"
#
# MAX_LENGTH = 512


# =================数据处理类=================
class ClaimsDataset(Dataset):
    def __init__(self, data_path, image_root, processor):
        self.data = []
        self.image_root = image_root
        self.processor = processor
        self.tokenizer = processor.tokenizer

        print(f"正在加载数据: {data_path}")
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.data.append(json.loads(line))
            print(f"成功加载 {len(self.data)} 条数据。")
        except FileNotFoundError:
            print(f"错误: 找不到文件 {data_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # ================= 修复部分 START =================
        # 检查 image 字段是否存在且不为 None
        image_file = item.get('image')

        if image_file:
            # 如果有图片路径，尝试加载
            rel_img_path = image_file.replace('\\', '/')
            image_path = os.path.join(self.image_root, rel_img_path)
            try:
                image = Image.open(image_path).convert("RGB")
            except Exception as e:
                print(f"Warning: Error loading image {image_path}: {e}")
                # 图片损坏 -> 使用全黑图片
                image = Image.new('RGB', (224, 224), (0, 0, 0))
        else:
            # 如果 json 中 image 为 null -> 使用全黑图片
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        # ================= 修复部分 END ===================

        prompt = item['instruction']
        answer = item['answer']

        # 处理 Image 和 Prompt
        inputs = self.processor(
            images=image,
            text=prompt,
            return_tensors="pt"
        )

        prompt_input_ids = inputs.input_ids.squeeze(0)

        # 处理 Answer
        answer_input_ids = self.tokenizer(
            answer,
            add_special_tokens=False,
            return_tensors="pt"
        ).input_ids.squeeze(0)

        eos_token = torch.tensor([self.tokenizer.eos_token_id])
        answer_input_ids = torch.cat([answer_input_ids, eos_token], dim=0)

        # 拼接
        full_input_ids = torch.cat([prompt_input_ids, answer_input_ids], dim=0)

        # 截断
        if len(full_input_ids) > MAX_LENGTH:
            full_input_ids = full_input_ids[:MAX_LENGTH]

        # 构建 Labels
        labels = torch.full_like(full_input_ids, -100)
        prompt_len = min(len(prompt_input_ids), MAX_LENGTH)
        labels[prompt_len:] = full_input_ids[prompt_len:]

        attention_mask = torch.ones_like(full_input_ids)

        return {
            "pixel_values": inputs.pixel_values.squeeze(0),
            "qformer_input_ids": inputs.qformer_input_ids.squeeze(0),
            "qformer_attention_mask": inputs.qformer_attention_mask.squeeze(0),
            "input_ids": full_input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }


# =================数据整理器=================
def collate_fn(batch):
    pixel_values = torch.stack([x['pixel_values'] for x in batch])
    qformer_input_ids = torch.nn.utils.rnn.pad_sequence([x['qformer_input_ids'] for x in batch], batch_first=True,
                                                        padding_value=1)
    qformer_attention_mask = torch.nn.utils.rnn.pad_sequence([x['qformer_attention_mask'] for x in batch],
                                                             batch_first=True, padding_value=0)

    input_ids = torch.nn.utils.rnn.pad_sequence([x['input_ids'] for x in batch], batch_first=True, padding_value=1)
    attention_mask = torch.nn.utils.rnn.pad_sequence([x['attention_mask'] for x in batch], batch_first=True,
                                                     padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence([x['labels'] for x in batch], batch_first=True, padding_value=-100)

    return {
        "pixel_values": pixel_values,
        "qformer_input_ids": qformer_input_ids,
        "qformer_attention_mask": qformer_attention_mask,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


# =================主程序=================
def main():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    print(f"正在加载 Processor: {MODEL_ID}")
    processor = InstructBlipProcessor.from_pretrained(MODEL_ID, use_fast=False)

    print(f"正在加载模型 (QLoRA 4-bit)...")
    model = InstructBlipForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto"
    )

    model.config.use_cache = False

    # peft_config = LoraConfig(
    #     r=16,
    #     lora_alpha=32,
    #     lora_dropout=0.05,
    #     bias="none",
    #     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    #     task_type="CAUSAL_LM"
    # )
    # 2. LoRA 配置 (从 Config 读取)
    peft_config = LoraConfig(
        r=cfg['train']['lora']['r'],
        lora_alpha=cfg['train']['lora']['alpha'],
        lora_dropout=cfg['train']['lora']['dropout'],
        bias="none",
        target_modules=cfg['train']['lora']['target_modules'],
        task_type="CAUSAL_LM"
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, peft_config)

    # 补丁: 修复 inputs_embeds 报错
    original_forward = model.base_model.forward

    def wrapped_forward(*args, **kwargs):
        kwargs.pop("inputs_embeds", None)
        return original_forward(*args, **kwargs)

    model.base_model.forward = wrapped_forward
    print("已应用 forward 补丁。")

    model.print_trainable_parameters()

    print("正在准备 Dataset...")
    train_dataset = ClaimsDataset(TRAIN_PATH, IMAGE_ROOT_PATH, processor)
    val_dataset = ClaimsDataset(VAL_PATH, IMAGE_ROOT_PATH, processor)

    # training_args = TrainingArguments(
    #     output_dir=OUTPUT_DIR,
    #     per_device_train_batch_size=2,
    #     per_device_eval_batch_size=2,
    #     gradient_accumulation_steps=4,
    #     num_train_epochs=3,
    #     learning_rate=2e-4,
    #     logging_steps=10,
    #     fp16=True,
    #     save_strategy="epoch",
    #     evaluation_strategy="epoch",
    #     save_total_limit=2,
    #     remove_unused_columns=False,
    #     dataloader_num_workers=4,
    #     report_to="tensorboard"
    # )
    # 3. 训练参数 (从 Config 读取)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=cfg['train']['batch_size'],
        per_device_eval_batch_size=cfg['train']['batch_size'],
        gradient_accumulation_steps=4,  # 也可以放入 config
        num_train_epochs=cfg['train']['num_epochs'],
        learning_rate=float(cfg['train']['learning_rate']),  # 确保转化为浮点数
        logging_steps=10,
        fp16=(cfg['train']['mixed_precision'] == "fp16"),
        save_strategy="epoch",
        evaluation_strategy="epoch",
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=cfg['train']['num_workers'],
        report_to="tensorboard"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn
    )

    print("开始训练...")
    trainer.train()

    print(f"保存模型到 {OUTPUT_DIR}")
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)


if __name__ == "__main__":
    main()