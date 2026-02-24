#!/usr/bin/env python
"""
Train Qwen2-VL with RAG-aware data.

This script is a modified version of train_qwen_vl.py that:
  1. Uses RAG-augmented training data (train_qwen_rag.json)
  2. Includes LoRA on both language and visual encoder projections
  3. Saves to a separate output directory

Usage:
    # First, generate RAG training data:
    python build_rag_training_data.py

    # Then train:
    python train_qwen_vl_rag.py
    python train_qwen_vl_rag.py --data-path ./data_qwen/train_qwen_rag.json --output-dir ./output_qwen_lora_rag
"""

import torch
import os
import json
import argparse
from dataclasses import dataclass, field
from typing import List, Optional
from datasets import load_dataset
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from qwen_vl_utils import process_vision_info
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True


def validate_images(data_path: str, base_dir: str, project_root: str) -> set:
    """
    Pre-scan all images in the dataset, return set of corrupt image paths to skip.
    This runs BEFORE training to avoid mid-training crashes.
    """
    print("=" * 60)
    print("PRE-TRAINING IMAGE VALIDATION")
    print("=" * 60)

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    corrupt = set()
    total = 0

    for item in data:
        for msg in item.get("messages", []):
            for c in msg.get("content", []):
                if c.get("type") != "image":
                    continue
                img_rel = c.get("image", "")
                if not img_rel:
                    continue

                total += 1

                # Resolve path (same logic as sanitize_messages)
                if img_rel.startswith(("http://", "https://", "data:image", "file://")):
                    img_path = img_rel[7:] if img_rel.startswith("file://") else img_rel
                else:
                    img_path = os.path.abspath(os.path.join(base_dir, img_rel))
                    if not os.path.exists(img_path) and project_root:
                        alt = os.path.abspath(os.path.join(project_root, img_rel))
                        if os.path.exists(alt):
                            img_path = alt
                        else:
                            stripped = img_rel.lstrip("./")
                            alt2 = os.path.abspath(os.path.join(project_root, stripped))
                            if os.path.exists(alt2):
                                img_path = alt2

                # Check file exists
                if not os.path.exists(img_path):
                    print(f"  MISSING: {img_path}")
                    corrupt.add(img_rel)
                    continue

                # Check file is not empty
                if os.path.getsize(img_path) == 0:
                    print(f"  EMPTY: {img_path}")
                    corrupt.add(img_rel)
                    continue

                # Try to fully load the image
                try:
                    with Image.open(img_path) as im:
                        im.load()  # Force full decode, catches truncated PNGs
                        im.convert("RGB")
                except Exception as e:
                    print(f"  CORRUPT: {img_path} — {e}")
                    corrupt.add(img_rel)

    print(f"\nScanned {total} images: {total - len(corrupt)} OK, {len(corrupt)} corrupt/missing")
    if corrupt:
        print(f"Corrupt images will be SKIPPED during training:")
        for p in sorted(corrupt):
            print(f"  - {p}")
    print("=" * 60)
    return corrupt


def filter_dataset_by_images(data_path: str, corrupt_images: set) -> str:
    """
    Filter out samples with corrupt images, save cleaned version.
    Returns path to the cleaned file.
    """
    if not corrupt_images:
        return data_path

    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cleaned = []
    removed = 0
    for item in data:
        has_corrupt = False
        for msg in item.get("messages", []):
            for c in msg.get("content", []):
                if c.get("type") == "image" and c.get("image", "") in corrupt_images:
                    has_corrupt = True
                    break
            if has_corrupt:
                break
        if has_corrupt:
            removed += 1
        else:
            cleaned.append(item)

    # Save cleaned version alongside original
    clean_path = data_path.replace(".json", "_clean.json")
    with open(clean_path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2, ensure_ascii=False)

    print(f"Filtered: {len(data)} → {len(cleaned)} samples ({removed} removed)")
    print(f"Cleaned data saved to: {clean_path}")
    return clean_path


def parse_args():
    parser = argparse.ArgumentParser(description="RAG-aware Qwen2-VL fine-tuning")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument(
        "--data-path", type=str,
        default="./data_qwen/train_qwen_rag.json",
        help="Path to RAG training data"
    )
    parser.add_argument(
        "--val-data-path", type=str,
        default="./data_qwen/val_qwen_rag.json",
        help="Path to RAG validation data"
    )
    parser.add_argument("--output-dir", type=str, default="./output_qwen_lora_rag")
    parser.add_argument("--max-length", type=int, default=2048,
                        help="Max token length (longer than original to accommodate context)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Lower LR than original for RAG fine-tuning")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-target", type=str, default="all",
                        choices=["all", "qv"],
                        help="Target modules: 'all' or 'qv' (q_proj, v_proj only)")
    parser.add_argument("--use-4bit", action="store_true", default=True)
    parser.add_argument("--run-name", type=str, default="qwen-vl-rag-v1")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Warmup ratio for learning rate scheduler")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    return parser.parse_args()


# ============================================================
# Data loading (identical to train_qwen_vl.py with sanitization)
# ============================================================

def sanitize_messages(messages, base_dir, project_root=None):
    """Rebuild messages into Qwen2-VL format with proper image paths."""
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
                    return None

                if isinstance(img, str) and not img.startswith(
                    ("http://", "https://", "data:image", "file://")
                ):
                    abs_path = os.path.abspath(os.path.join(base_dir, img))
                    # Fallback: if resolved path doesn't exist, try project root
                    if not os.path.exists(abs_path) and project_root:
                        alt_path = os.path.abspath(os.path.join(project_root, img))
                        if os.path.exists(alt_path):
                            abs_path = alt_path
                        else:
                            # Also try stripping leading ../
                            stripped = img.lstrip("./")
                            alt_path2 = os.path.abspath(os.path.join(project_root, stripped))
                            if os.path.exists(alt_path2):
                                abs_path = alt_path2
                    img = "file://" + abs_path

                new_m["content"].append({"type": "image", "image": img})

            elif t == "text":
                txt = item.get("text", None)
                if txt is None:
                    return None
                new_m["content"].append({"type": "text", "text": txt})

        out.append(new_m)
    return out


def load_data(data_path, processor, max_length=2048):
    """Load and prepare training dataset."""
    dataset = load_dataset("json", data_files=data_path, split="train")
    base_dir = os.path.dirname(os.path.abspath(data_path))
    # Project root: two levels up from data_qwen/ (data_qwen -> Qwen2-VL -> project root)
    project_root = os.path.abspath(os.path.join(base_dir, "..", ".."))

    def collate_fn(examples):
        cleaned = []
        for ex in examples:
            cm = sanitize_messages(ex["messages"], base_dir, project_root)
            if cm is not None:
                cleaned.append(cm)

        if len(cleaned) == 0:
            raise ValueError("All samples in this batch are invalid.")

        # Try processing; skip samples with corrupted images
        valid = []
        for m in cleaned:
            try:
                txt = processor.apply_chat_template(
                    m, tokenize=False, add_generation_prompt=False
                )
                img_inp, vid_inp = process_vision_info([m])
                valid.append((txt, img_inp, vid_inp))
            except (OSError, Exception) as e:
                print(f"WARNING: Skipping sample due to error: {e}")
                continue

        if len(valid) == 0:
            raise ValueError("All samples in this batch are invalid.")

        texts = [v[0] for v in valid]
        image_inputs = [img for v in valid if v[1] for img in v[1]]
        video_inputs = [vid for v in valid if v[2] for vid in v[2]]

        inputs = processor(
            text=texts,
            images=image_inputs if image_inputs else None,
            videos=video_inputs if video_inputs else None,
            padding=True,
            return_tensors="pt",
        )

        # Truncate AFTER tokenization to avoid cutting image/video tokens
        if inputs["input_ids"].shape[1] > max_length:
            for key in inputs:
                if hasattr(inputs[key], "shape") and len(inputs[key].shape) >= 2 and inputs[key].shape[1] > max_length:
                    inputs[key] = inputs[key][:, :max_length]

        labels = inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        inputs["labels"] = labels
        return inputs

    return dataset, collate_fn


def get_target_modules(mode: str) -> list:
    """Get LoRA target modules based on mode."""
    if mode == "all":
        return [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]
    elif mode == "qv":
        return ["q_proj", "v_proj"]
    else:
        raise ValueError(f"Unknown target mode: {mode}")


def main():
    args = parse_args()

    print(f"Loading model: {args.model_id}")
    print(f"Training data: {args.data_path}")
    print(f"Output dir: {args.output_dir}")
    print(f"Max length: {args.max_length} (increased for RAG context)")

    # 1. Processor
    processor = Qwen2VLProcessor.from_pretrained(
        args.model_id,
        min_pixels=256 * 256,
        max_pixels=1280 * 1280,
    )

    # 2. Model
    quant_config = None
    if args.use_4bit:
        quant_config = {
            "load_in_4bit": True,
            "bnb_4bit_compute_dtype": torch.bfloat16,
        }

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="auto",
        quantization_config=quant_config,
    )

    if args.use_4bit:
        model = prepare_model_for_kbit_training(model)

    # 3. LoRA
    target_modules = get_target_modules(args.lora_target)
    print(f"LoRA target modules: {target_modules}")

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=target_modules,
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 4. Pre-training image validation
    data_base_dir = os.path.dirname(os.path.abspath(args.data_path))
    proj_root = os.path.abspath(os.path.join(data_base_dir, "..", ".."))

    # Validate & filter training data
    corrupt_train = validate_images(args.data_path, data_base_dir, proj_root)
    actual_train_path = filter_dataset_by_images(args.data_path, corrupt_train)

    # Validate & filter validation data
    actual_val_path = args.val_data_path
    if os.path.exists(args.val_data_path):
        corrupt_val = validate_images(args.val_data_path, data_base_dir, proj_root)
        actual_val_path = filter_dataset_by_images(args.val_data_path, corrupt_val)

    # 5. Load data (using cleaned paths)
    train_dataset, collate_fn = load_data(
        actual_train_path, processor, args.max_length
    )

    # Optional: load val dataset for eval during training
    eval_dataset = None
    eval_collate_fn = None
    if os.path.exists(actual_val_path):
        eval_dataset, eval_collate_fn = load_data(
            actual_val_path, processor, args.max_length
        )
        print(f"Loaded validation set: {len(eval_dataset)} samples")

    # 5. Training arguments
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        report_to="wandb",
        run_name=args.run_name,
        logging_steps=1,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset else "no",
        fp16=False,
        bf16=True,
        logging_dir="./logs",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        gradient_checkpointing=True,  # Save VRAM for longer sequences
    )

    # 6. Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
    )

    print("Start RAG-aware training...")
    trainer.train()

    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"Training finished. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
