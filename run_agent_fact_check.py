#!/usr/bin/env python
"""
Run Agent-based Fact-Checking

Uses a ReAct-style agent with tool calling (web_search, fetch_page_content,
verify_image, submit_verdict) to autonomously verify claims.

Usage:
    # Basic run (loads agent_config.yaml defaults)
    python run_agent_fact_check.py

    # Specify LoRA adapter
    python run_agent_fact_check.py --lora-adapter Qwen2-VL/output_qwen_lora_with_prompt_all

    # Limit number of claims processed
    python run_agent_fact_check.py --limit 10

    # Use custom config
    python run_agent_fact_check.py --config config/agent_config.yaml

    # Run with images
    python run_agent_fact_check.py --with-images

    # Quiet mode (no per-turn output)
    python run_agent_fact_check.py --quiet
"""

import argparse
import json
import os
import sys
import time
import logging
from typing import Dict, Any, List, Optional

import yaml
try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.agent.tools import ToolExecutor
from src.agent.agent import FactCheckAgent, AgentEpisode
from src.agent.model_client import QwenToolCallingClient
from src.agent.query_engine import AgentQueryEngine

logger = logging.getLogger(__name__)


def _load_env_file_fallback(env_path: str) -> None:
    """
    Minimal .env loader used when python-dotenv is unavailable.
    Supports simple KEY=VALUE lines.
    """
    if not os.path.exists(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip().strip('"').strip("'")
                if key and key not in os.environ:
                    os.environ[key] = val
    except Exception as exc:
        logger.warning("Failed to load .env via fallback loader: %s", exc)


# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run agent-based fact-checking with tool calling"
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/agent_config.yaml",
        help="Path to agent config YAML file",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input dataset (overrides config)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to output result file (overrides config)",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Base model path (overrides config)",
    )
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default=None,
        help="Path to LoRA adapter (overrides config; 'none' to disable)",
    )
    parser.add_argument(
        "--with-images",
        action="store_true",
        help="Include claim images in agent prompts",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Max number of claims to process",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-turn agent output",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default=None,
        help=(
            "Path to test_qwen_with_prompt.json (Qwen2-VL training-data format). "
            "When provided, overrides --input and auto-enables --with-images."
        ),
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> Dict[str, Any]:
    """Load and return the YAML config dict."""
    if not os.path.exists(config_path):
        print(f"Error: config file not found: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------

# Label normalisation: Qwen training data uses "Unknown"; agent uses "Unverifiable"
_LABEL_MAP = {"unknown": "Unverifiable", "mixture": "Mixture",
              "true": "True", "false": "False", "unverifiable": "Unverifiable"}


def _normalise_label(raw: str) -> str:
    return _LABEL_MAP.get(raw.strip().lower(), raw.strip())


def load_qwen_json(
    path: str,
    limit: Optional[int] = None,
    image_base_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Load claims from a test_qwen_with_prompt.json (or test_qwen.json) file.

    Each item has the shape::

        {
          "messages": [
            {"role": "user", "content": [
              {"type": "image", "image": "../data/.../blur_HASH_0.png"},
              {"type": "text",  "text": "Claim: ...\nDetermine..."}
            ]},
            {"role": "assistant", "content": [
              {"type": "text", "text": "True. rationale..."}
            ]}
          ]
        }

    Returns records compatible with the standard ``load_dataset`` schema.
    """
    import re as _re

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")

    project_root = os.path.dirname(os.path.abspath(__file__))
    json_dir = os.path.dirname(os.path.abspath(path))  # e.g. .../Qwen2-VL/data_qwen/
    # Image paths like "../data/..." are relative to the parent of json_dir
    # (i.e. the Qwen2-VL/ folder that contains the data_qwen/ subdir).
    img_resolve_base = os.path.dirname(json_dir)
    records = []

    for item in data:
        messages = item.get("messages", [])
        if len(messages) < 1:
            continue

        user_content = messages[0].get("content", [])
        if not isinstance(user_content, list):
            continue

        # --- Extract claim text ---
        claim = ""
        raw_image_path = ""
        for part in user_content:
            if part.get("type") == "text":
                txt = part.get("text", "")
                if "Claim:" in txt:
                    claim = txt.split("Claim:")[1].split("\n")[0].strip()
            elif part.get("type") == "image":
                raw_image_path = part.get("image", "")

        if not claim:
            continue

        # --- Resolve image path ---
        # Paths in the JSON are relative to the JSON file's directory, e.g.
        # "../data/blurred_images_full/blur_HASH.png" when the JSON lives in
        # Qwen2-VL/data_qwen/ resolves to data/blurred_images_full/.
        image_path = ""
        if raw_image_path:
            candidate = os.path.normpath(
                os.path.join(img_resolve_base, raw_image_path)
            )
            if os.path.exists(candidate):
                image_path = candidate
            elif image_base_dir:
                candidate2 = os.path.join(
                    image_base_dir, os.path.basename(raw_image_path)
                )
                if os.path.exists(candidate2):
                    image_path = candidate2

        # --- Extract claim_id from image filename (blur_HASH_0.png) ---
        claim_id = ""
        if raw_image_path:
            m = _re.search(r"blur_([a-f0-9]+)_", os.path.basename(raw_image_path))
            if m:
                claim_id = m.group(1)

        # --- Extract ground-truth label ---
        label = ""
        if len(messages) >= 2:
            asst_content = messages[1].get("content", [])
            if isinstance(asst_content, list):
                for part in asst_content:
                    if part.get("type") == "text":
                        first_word = part["text"].strip().split()[0].rstrip(".,:;")
                        label = _normalise_label(first_word)
                        break
            elif isinstance(asst_content, str):
                first_word = asst_content.strip().split()[0].rstrip(".,:;")
                label = _normalise_label(first_word)

        records.append({
            "claim_id":   claim_id,
            "claim":      claim,
            "label":      label,
            "image_path": image_path,
        })

    if limit:
        records = records[:limit]

    return records


def load_dataset(path: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """
    Load claims from a JSONL file.

    Expects each line to have at least:
      - ``claim`` or ``claim_text``
      - ``label`` or ``claim_label``  (ground truth)
    Optionally:
      - ``image_path`` or ``screenshot_path``
      - ``claim_id``
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            claim = obj.get("claim") or obj.get("claim_text", "")
            if not claim:
                continue

            records.append({
                "claim_id": obj.get("claim_id", obj.get("id", "")),
                "claim": claim,
                "label": obj.get("label") or obj.get("claim_label", ""),
                "image_path": obj.get("image_path") or obj.get("screenshot_path", ""),
            })

    if limit:
        records = records[:limit]

    return records


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # Load .env so ${TAVILY_API_KEY} and other env placeholders can resolve.
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if load_dotenv is not None:
        load_dotenv(env_path)
    else:
        _load_env_file_fallback(env_path)

    args = parse_args()

    # ---- Load config ----
    cfg = load_config(args.config)
    agent_cfg = cfg.get("agent", {})
    model_cfg = cfg.get("model", {})
    search_cfg = cfg.get("search", {})
    fetch_cfg = cfg.get("fetch", {})
    paths_cfg = cfg.get("paths", {})

    # ---- Apply CLI overrides ----
    if args.base_model:
        model_cfg["base_model_path"] = args.base_model
    if args.lora_adapter:
        if args.lora_adapter.lower() == "none":
            model_cfg["lora_adapter_path"] = None
        else:
            model_cfg["lora_adapter_path"] = args.lora_adapter
    if args.quiet:
        agent_cfg["verbose"] = False

    input_path = args.input or paths_cfg.get("input_dataset", "")
    output_path = args.output or paths_cfg.get(
        "output_file", "data/inference_results/agent_results.json"
    )
    image_dir = paths_cfg.get("image_dir", "data/blurred_images_full")

    # --test-data overrides --input and enables images automatically
    test_data_path = getattr(args, "test_data", None)
    if test_data_path:
        input_path = test_data_path
        if not args.with_images:
            args.with_images = True   # images embedded in the JSON
        print(f"[test-data mode] Using Qwen JSON loader: {test_data_path}")

    # ---- Logging ----
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    # ---- Print banner ----
    print("=" * 60)
    print("  Agent-Based Fact-Checking")
    print("=" * 60)
    print(f"Config:        {os.path.abspath(args.config)}")
    print(f"Input:         {input_path}")
    print(f"Output:        {output_path}")
    print(f"Base model:    {model_cfg.get('base_model_path')}")
    print(f"LoRA adapter:  {model_cfg.get('lora_adapter_path') or '(none)'}")
    print(f"Max turns:     {agent_cfg.get('max_turns', 10)}")
    print(f"Max searches:  {agent_cfg.get('max_searches', 8)}")
    print(f"Use tool role: {agent_cfg.get('use_tool_role', False)}")
    print(f"With images:   {args.with_images}")
    print(f"Limit:         {args.limit or 'all'}")
    print("=" * 60)

    # ---- Load dataset ----
    if not os.path.exists(input_path):
        print(f"Error: input dataset not found: {input_path}")
        sys.exit(1)

    if test_data_path:
        # Qwen2-VL JSON format (test_qwen_with_prompt.json / test_qwen.json)
        records = load_qwen_json(
            test_data_path,
            limit=args.limit,
            image_base_dir=image_dir,
        )
        print(f"Loaded {len(records)} claims from {test_data_path} (Qwen JSON format)")
    else:
        # Standard JSONL format
        records = load_dataset(input_path, limit=args.limit)
        print(f"Loaded {len(records)} claims from {input_path}")

    # ---- Build components ----
    model_client = QwenToolCallingClient(
        base_model_path=model_cfg.get("base_model_path", "Qwen/Qwen2-VL-7B-Instruct"),
        lora_adapter_path=model_cfg.get("lora_adapter_path"),
        device=model_cfg.get("device", "auto"),
        max_new_tokens=model_cfg.get("max_new_tokens", 1024),
        do_sample=model_cfg.get("do_sample", False),
        temperature=model_cfg.get("temperature", 0.1),
        repetition_penalty=model_cfg.get("repetition_penalty", 1.2),
    )

    # ---- Build query engine (optional) ----
    query_engine_cfg = cfg.get("query_engine", {})
    query_engine = None
    if query_engine_cfg.get("enabled", False):
        query_engine = AgentQueryEngine.from_config(query_engine_cfg)
        print(f"QueryEngine enabled (model_dir={query_engine_cfg.get('model_dir')})")
    else:
        print("QueryEngine disabled (set query_engine.enabled: true in config to enable)")

    tool_executor = ToolExecutor(
        search_config=search_cfg,
        fetch_config=fetch_cfg,
        max_searches=agent_cfg.get("max_searches", 8),
        query_engine=query_engine,
    )

    agent = FactCheckAgent(
        model_client=model_client,
        tool_executor=tool_executor,
        max_turns=agent_cfg.get("max_turns", 10),
        max_searches=agent_cfg.get("max_searches", 8),
        verbose=agent_cfg.get("verbose", True),
        top_k_context=agent_cfg.get("top_k_context", 5),
        max_context_length=agent_cfg.get("max_context_length", 2000),
        force_initial_search=agent_cfg.get("force_initial_search", True),
        verdict_prompt_style=agent_cfg.get("verdict_prompt_style", "direct"),
        use_tool_role=agent_cfg.get("use_tool_role", False),
    )

    # ---- Run episodes ----
    results = []
    correct = 0
    total = 0
    start_time = time.time()

    for idx, record in enumerate(records):
        claim = record["claim"]
        ground_truth = record["label"]
        claim_id = record.get("claim_id", idx)

        # Resolve image path
        image_path = None
        if args.with_images and record.get("image_path"):
            candidate = record["image_path"]
            if not os.path.isabs(candidate):
                candidate = os.path.join(image_dir, os.path.basename(candidate))
            if os.path.exists(candidate):
                image_path = candidate

        print(f"\n{'='*60}")
        print(f"[{idx+1}/{len(records)}] Claim: {claim[:100]}...")
        print(f"Ground truth: {ground_truth}")

        episode: AgentEpisode = agent.run(claim=claim, image_path=image_path)

        # Check accuracy
        is_correct = (
            episode.verdict
            and episode.verdict.lower() == ground_truth.lower()
        )
        if is_correct:
            correct += 1
        total += 1

        result_entry = {
            "claim_id": claim_id,
            "claim": claim,
            "ground_truth": ground_truth,
            "verdict": episode.verdict,
            "justification": episode.justification,
            "confidence": episode.confidence,
            "num_searches": episode.num_searches,
            "num_turns": len(episode.turns),
            "finished": episode.finished,
            "correct": is_correct,
            "image_used": image_path is not None,
        }
        results.append(result_entry)

        print(f"Verdict: {episode.verdict} | GT: {ground_truth} | "
              f"{'✓' if is_correct else '✗'}")

    elapsed = time.time() - start_time

    # ---- Summary ----
    accuracy = (correct / total * 100) if total > 0 else 0.0
    avg_searches = (
        sum(r["num_searches"] for r in results) / len(results)
        if results else 0
    )
    avg_turns = (
        sum(r["num_turns"] for r in results) / len(results)
        if results else 0
    )

    summary = {
        "total_claims": total,
        "correct": correct,
        "accuracy": round(accuracy, 2),
        "avg_searches_per_claim": round(avg_searches, 2),
        "avg_turns_per_claim": round(avg_turns, 2),
        "elapsed_seconds": round(elapsed, 1),
        "model": model_cfg.get("base_model_path"),
        "lora_adapter": model_cfg.get("lora_adapter_path"),
        "max_turns": agent_cfg.get("max_turns", 10),
        "max_searches": agent_cfg.get("max_searches", 8),
    }

    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"Total:      {total}")
    print(f"Correct:    {correct}")
    print(f"Accuracy:   {accuracy:.2f}%")
    print(f"Avg search: {avg_searches:.1f} per claim")
    print(f"Avg turns:  {avg_turns:.1f} per claim")
    print(f"Time:       {elapsed:.1f}s")

    # ---- Save results ----
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output_data = {
        "summary": summary,
        "results": results,
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
