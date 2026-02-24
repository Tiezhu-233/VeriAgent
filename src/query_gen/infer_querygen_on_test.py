#!/usr/bin/env python
"""
Run query-gen inference on test_qwen.json using fine-tuned qwen25-1p5b-querygen-text-sft.

Extracts claims from test_qwen.json, generates search queries via the fine-tuned model,
and outputs test_predictions.jsonl in the same format used by the retrieval pipeline.

Usage:
    python infer_querygen_on_test.py
    python infer_querygen_on_test.py --input Qwen2-VL/data_qwen/test_qwen.json --output test_predictions.jsonl
    python infer_querygen_on_test.py --batch-size 4
"""

import argparse
import json
import os
import re
import sys
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM


MODEL_DIR = "src/query_gen/qwen25-1p5b-querygen-text-sft"
SYSTEM_PROMPT = (
    "You output ONLY a valid JSON object with keys: keywords, question, source_hint. "
    "No extra text."
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run query-gen inference on test_qwen.json"
    )
    parser.add_argument(
        "--input", type=str,
        default="Qwen2-VL/data_qwen/test_qwen.json",
        help="Path to test data JSON file"
    )
    parser.add_argument(
        "--output", type=str,
        default="src/query_gen/query_gen_splits/test_predictions.jsonl",
        help="Path to output JSONL file"
    )
    parser.add_argument(
        "--model-dir", type=str,
        default=MODEL_DIR,
        help="Path to fine-tuned query-gen model"
    )
    parser.add_argument(
        "--max-new-tokens", type=int, default=256,
        help="Max new tokens to generate"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit number of samples to process"
    )
    return parser.parse_args()


def extract_claim_and_id(item):
    """Extract claim text and claim_id from a test_qwen.json item."""
    claim_text = ""
    claim_id = ""

    user_content = item["messages"][0]["content"]
    for c in user_content:
        if c["type"] == "text":
            text = c["text"]
            if "Claim:" in text:
                claim_text = text.split("Claim:")[1].split("\n")[0].strip()
        if c["type"] == "image":
            # Extract claim_id from image filename: blur_HASH_0.png
            filename = os.path.basename(c["image"])
            match = re.search(r"blur_([a-f0-9]+)_", filename)
            if match:
                claim_id = match.group(1)

    return claim_id, claim_text


def extract_gt_text(item):
    """Extract ground truth answer from test_qwen.json item."""
    try:
        assistant_content = item["messages"][1]["content"]
        for c in assistant_content:
            if c["type"] == "text":
                return c["text"]
    except (KeyError, IndexError):
        pass
    return ""


def load_model(model_dir):
    """Load the fine-tuned model and tokenizer."""
    print(f"Loading model from {model_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir, device_map="auto", torch_dtype=torch.bfloat16
    )
    model.eval()
    print(f"Model loaded on {model.device}")
    return tokenizer, model


def infer_single(tokenizer, model, claim_text):
    """
    Run inference for a single claim.

    Returns:
        (pred_text, pred_json, messages) - raw text, parsed JSON (or None), prompt messages
    """
    user_msg = (
        f"Claim: {claim_text}\n\n"
        f"Provide search queries and potential sources to verify this claim."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=256,
            repetition_penalty=1.1,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False,
        )

    gen_ids = out[0][inputs.input_ids.shape[1]:]
    pred_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

    # Try parsing as JSON
    pred_json = None
    try:
        pred_json = json.loads(pred_text)
    except json.JSONDecodeError:
        # Try to extract JSON from the text
        json_match = re.search(r"\{.*\}", pred_text, re.DOTALL)
        if json_match:
            try:
                pred_json = json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

    return pred_text, pred_json, messages


def main():
    args = parse_args()

    # Validate input
    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    if not os.path.exists(args.model_dir):
        print(f"Error: Model directory not found: {args.model_dir}")
        sys.exit(1)

    # Load test data
    print(f"Loading test data from {args.input}...")
    with open(args.input, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"  Loaded {len(test_data)} samples")

    if args.limit:
        test_data = test_data[: args.limit]
        print(f"  Limited to {len(test_data)} samples")

    # Load model
    tokenizer, model = load_model(args.model_dir)

    # Run inference
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    results = []
    success = 0
    fail_parse = 0

    print(f"\nRunning inference on {len(test_data)} claims...")
    with open(args.output, "w", encoding="utf-8") as fout:
        for item in tqdm(test_data, desc="Inference"):
            claim_id, claim_text = extract_claim_and_id(item)
            gt_text = extract_gt_text(item)

            if not claim_text:
                continue

            pred_text, pred_json, prompt_messages = infer_single(
                tokenizer, model, claim_text
            )

            record = {
                "id": claim_id,
                "prompt_messages": prompt_messages,
                "pred_text": pred_text,
                "pred_json": pred_json,
                "gt_text": gt_text,
                "gt_json": None,
            }

            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            results.append(record)

            if pred_json is not None:
                success += 1
            else:
                fail_parse += 1

    # Summary
    print(f"\nDone! Results saved to {args.output}")
    print(f"  Total: {len(results)}")
    print(f"  Valid JSON: {success}")
    print(f"  Parse failures: {fail_parse}")

    if results:
        print(f"\nSample output:")
        sample = results[0]
        print(f"  Claim ID: {sample['id']}")
        print(f"  Prediction: {sample['pred_text'][:200]}")


if __name__ == "__main__":
    main()
