#!/usr/bin/env python
"""
Generate RAG-aware training data for Qwen2-VL fine-tuning.

Takes the existing training data (train_qwen_with_prompt.json) and augments it
with evidence context from parsed_full.jsonl, so the model learns to use
retrieved evidence for claim verification.

Produces two training modes:
  1. With context (evidence injected into prompt) ~70%
  2. Without context (original format) ~30%
This mixed approach prevents the model from becoming dependent on context
while teaching it to leverage evidence when available.

Usage:
    python build_rag_training_data.py
    python build_rag_training_data.py --context-ratio 0.7 --output Qwen2-VL/data_qwen/train_qwen_rag.json


import argparse
import json
import os
import re
import random
from typing import Dict, List, Optional, Any
from urllib.parse import urlparse


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate RAG-aware training data"
    )
    parser.add_argument(
        "--train-data", type=str,
        default="Qwen2-VL/data_qwen/train_qwen_with_prompt.json",
        help="Path to original training data JSON"
    )
    parser.add_argument(
        "--parsed-full", type=str,
        default="data/fullfact_dataset/parsed_full.jsonl",
        help="Path to parsed_full.jsonl with evidence"
    )
    parser.add_argument(
        "--fullfact-reasoning", type=str,
        default="data/fullfact_dataset/fullfact_with_reasoning.jsonl",
        help="Path to fullfact_with_reasoning.jsonl"
    )
    parser.add_argument(
        "--output", type=str,
        default="Qwen2-VL/data_qwen/train_qwen_rag.json",
        help="Output path for RAG training data"
    )
    parser.add_argument(
        "--output-val", type=str,
        default="Qwen2-VL/data_qwen/val_qwen_rag.json",
        help="Output path for RAG validation data"
    )
    parser.add_argument(
        "--context-ratio", type=float, default=0.7,
        help="Ratio of samples that include context (0.0 to 1.0)"
    )
    parser.add_argument(
        "--max-context-length", type=int, default=1500,
        help="Maximum character length for context"
    )
    parser.add_argument(
        "--top-k-evidence", type=int, default=3,
        help="Maximum number of evidence pieces to include"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--also-build-val", action="store_true", default=True,
        help="Also build RAG validation set from val_qwen_with_prompt.json"
    )
    return parser.parse_args()


# ========== Source credibility (mirrors reranker.py) ==========

TRUSTED_DOMAINS = {
    "gov.uk": ("official", 0.95),
    "ons.gov.uk": ("official", 1.0),
    "parliament.uk": ("official", 0.95),
    "bankofengland.co.uk": ("official", 0.95),
    "bbc.co.uk": ("news", 0.9),
    "bbc.com": ("news", 0.9),
    "reuters.com": ("news", 0.9),
    "theguardian.com": ("news", 0.8),
    "ft.com": ("news", 0.85),
    "nature.com": ("academic", 0.95),
    "ncbi.nlm.nih.gov": ("academic", 0.95),
    "fullfact.org": ("factcheck", 0.95),
}


def classify_url(url: str):
    """Classify a URL and return (source_type, credibility_score, domain)."""
    try:
        domain = urlparse(url).netloc.lower()
        if domain.startswith("www."):
            domain = domain[4:]
    except Exception:
        return "other", 0.5, url

    # Check exact match
    if domain in TRUSTED_DOMAINS:
        stype, score = TRUSTED_DOMAINS[domain]
        return stype, score, domain

    # Check parent domain
    parts = domain.split(".")
    for i in range(len(parts) - 1):
        parent = ".".join(parts[i:])
        if parent in TRUSTED_DOMAINS:
            stype, score = TRUSTED_DOMAINS[parent]
            return stype, score, domain

    return "other", 0.5, domain


def build_evidence_context(
    parsed_item: Dict[str, Any],
    top_k: int = 3,
    max_length: int = 1500
) -> Optional[str]:
    """
    Build a simulated retrieval context from parsed_full.jsonl evidence.

    Uses justification text and evidence links to mimic what the retrieval
    pipeline would produce.
    """
    justification = parsed_item.get("justification", "")
    evidence_list = parsed_item.get("evidence", [])
    sci_digest = parsed_item.get("sci_digest", "")
    verdict_text = parsed_item.get("verdict_text", "")

    if not justification and not evidence_list:
        return None

    sources = []

    # Source 1: Use justification as the main evidence (simulates fetched content)
    if justification:
        # Extract first URL from evidence for this source
        first_url = ""
        first_domain = "fullfact.org"
        if evidence_list:
            links = evidence_list[0].get("links", [])
            if links:
                first_url = links[0]
                _, _, first_domain = classify_url(first_url)

        source_type, score, _ = classify_url(
            parsed_item.get("url", "https://fullfact.org")
        )

        # Truncate justification to avoid leaking too much
        # Take first 400 chars (roughly what a fetched page excerpt looks like)
        just_excerpt = justification[:400]
        if len(justification) > 400:
            just_excerpt += "..."

        sources.append({
            "source_type": source_type,
            "score": score,
            "title": parsed_item.get("claim", "Evidence"),
            "text": just_excerpt,
            "url": parsed_item.get("url", "")
        })

    # Source 2+: Evidence links with their context sentences
    for ev in evidence_list[:top_k]:
        links = ev.get("links", [])
        sentence = ev.get("sentence", "")
        if not links:
            continue
        url = links[0]
        source_type, score, domain = classify_url(url)

        # Build a snippet from the sentence
        text = f"Evidence related to: {sentence}" if sentence else "Supporting evidence"

        sources.append({
            "source_type": source_type,
            "score": score,
            "title": domain,
            "text": text,
            "url": url
        })

    # Source from sci_digest if available
    if sci_digest and len(sources) < top_k:
        sources.append({
            "source_type": "factcheck",
            "score": 0.9,
            "title": "Summary",
            "text": sci_digest[:300],
            "url": ""
        })

    if not sources:
        return None

    # Format exactly like RetrievedContext.format_context() in inference.py
    context_parts = []
    for i, src in enumerate(sources[:top_k], 1):
        context_parts.append(
            f"[Source {i}] ({src['source_type']}, relevance: {src['score']:.2f})\n"
            f"Title: {src['title']}\n"
            f"Content: {src['text']}\n"
            f"URL: {src['url']}"
        )

    context = "\n\n".join(context_parts)

    # Truncate if needed
    if len(context) > max_length:
        context = context[:max_length] + "..."

    return context


def build_rag_prompt(claim: str, context: str) -> str:
    """Build the RAG-aware prompt (matches inference.py format exactly)."""
    return (
        f"You are a fact-checking assistant. Use the following retrieved evidence "
        f"to help verify the claim.\n\n"
        f"=== Retrieved Evidence ===\n"
        f"{context}\n\n"
        f"=== Claim to Verify ===\n"
        f"Claim: {claim}\n\n"
        f"Based on the evidence above and the image (if provided), "
        f"determine the truthfulness of this claim and explain briefly."
    )


def build_no_context_prompt(claim: str) -> str:
    """Build prompt without context (original format)."""
    return (
        f"Claim: {claim}\n"
        f"Determine the truthfulness and explain briefly."
    )


def extract_claim_id_from_image(image_path: str) -> Optional[str]:
    """Extract claim_id hash from image filename."""
    filename = os.path.basename(image_path)
    match = re.search(r"blur_([a-f0-9]+)_", filename)
    if match:
        return match.group(1)
    return None


def extract_claim_text(item: Dict) -> str:
    """Extract claim text from a training item."""
    for c in item["messages"][0]["content"]:
        if c["type"] == "text":
            text = c["text"]
            if "Claim:" in text:
                return text.split("Claim:")[1].split("\n")[0].strip()
    return ""


def process_dataset(
    data_path: str,
    parsed: Dict[str, Dict],
    context_ratio: float,
    top_k: int,
    max_context_length: int,
    rng: random.Random
) -> List[Dict]:
    """Process a dataset (train or val) and inject RAG context."""
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    output = []
    stats = {"total": 0, "with_context": 0, "no_context": 0, "no_evidence": 0}

    for item in data:
        stats["total"] += 1

        # Extract claim_id from image
        claim_id = None
        image_path = None
        for c in item["messages"][0]["content"]:
            if c["type"] == "image":
                image_path = c["image"]
                claim_id = extract_claim_id_from_image(image_path)
                break

        claim_text = extract_claim_text(item)

        # Get ground truth answer (keep original)
        gt_answer = ""
        try:
            gt_answer = item["messages"][1]["content"][0]["text"]
        except (KeyError, IndexError):
            continue

        # Decide whether to inject context
        inject_context = rng.random() < context_ratio

        context = None
        if inject_context and claim_id and claim_id in parsed:
            context = build_evidence_context(
                parsed[claim_id],
                top_k=top_k,
                max_length=max_context_length
            )

        # Build new item
        new_item = {"messages": []}

        # User message
        user_content = []
        if image_path:
            user_content.append({"type": "image", "image": image_path})

        if context:
            prompt_text = build_rag_prompt(claim_text, context)
            stats["with_context"] += 1
        else:
            prompt_text = build_no_context_prompt(claim_text)
            if inject_context:
                stats["no_evidence"] += 1
            else:
                stats["no_context"] += 1

        user_content.append({"type": "text", "text": prompt_text})
        new_item["messages"].append({"role": "user", "content": user_content})

        # Assistant message (unchanged)
        new_item["messages"].append({
            "role": "assistant",
            "content": [{"type": "text", "text": gt_answer}]
        })

        output.append(new_item)

    return output, stats


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    # Load parsed_full.jsonl (evidence source)
    print(f"Loading evidence from {args.parsed_full}...")
    parsed = {}
    with open(args.parsed_full, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                parsed[item["claim_id"]] = item
            except (json.JSONDecodeError, KeyError):
                continue
    print(f"  Loaded {len(parsed)} evidence entries")

    # Process training data
    print(f"\nProcessing training data from {args.train_data}...")
    train_output, train_stats = process_dataset(
        args.train_data, parsed,
        args.context_ratio, args.top_k_evidence,
        args.max_context_length, rng
    )

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(train_output, f, indent=2, ensure_ascii=False)

    print(f"  Saved {len(train_output)} training samples to {args.output}")
    print(f"  Stats: {train_stats}")

    # Process validation data if requested
    if args.also_build_val:
        val_input = args.train_data.replace("train_", "val_")
        if os.path.exists(val_input):
            print(f"\nProcessing validation data from {val_input}...")
            val_output, val_stats = process_dataset(
                val_input, parsed,
                args.context_ratio, args.top_k_evidence,
                args.max_context_length, rng
            )

            with open(args.output_val, "w", encoding="utf-8") as f:
                json.dump(val_output, f, indent=2, ensure_ascii=False)

            print(f"  Saved {len(val_output)} validation samples to {args.output_val}")
            print(f"  Stats: {val_stats}")
        else:
            print(f"  Validation file not found: {val_input}, skipping")

    # Also build test set (always with context for evaluation)
    test_input = args.train_data.replace("train_", "test_")
    if os.path.exists(test_input):
        print(f"\nProcessing test data from {test_input}...")
        test_output, test_stats = process_dataset(
            test_input, parsed,
            context_ratio=1.0,  # All test samples get context
            top_k=args.top_k_evidence,
            max_context_length=args.max_context_length,
            rng=rng
        )

        test_out_path = args.output.replace("train_", "test_")
        with open(test_out_path, "w", encoding="utf-8") as f:
            json.dump(test_output, f, indent=2, ensure_ascii=False)

        print(f"  Saved {len(test_output)} test samples to {test_out_path}")
        print(f"  Stats: {test_stats}")

    # Print sample
    print("\n" + "=" * 60)
    print("SAMPLE RAG-AWARE TRAINING ITEM (with context):")
    print("=" * 60)
    for item in train_output:
        for c in item["messages"][0]["content"]:
            if c["type"] == "text" and "Retrieved Evidence" in c["text"]:
                print("USER PROMPT:")
                print(c["text"][:800])
                print("\nASSISTANT:")
                print(item["messages"][1]["content"][0]["text"][:300])
                print("=" * 60)
                break
        else:
            continue
        break

    print("\nDone!")


if __name__ == "__main__":
    main()
