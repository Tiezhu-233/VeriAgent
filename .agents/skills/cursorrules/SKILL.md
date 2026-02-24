---
name: cursorrules
description: Describe what this skill does and when to use it. Include keywords that help agents identify relevant tasks.
---
Define the functionality provided by this skill, including detailed instructions and examples
# FullFact Multimodal RAG Fact-Checking — AI Coding Skill

## Project Overview
This is a multimodal RAG (Retrieval-Augmented Generation) fact-checking system built on **Qwen2-VL-7B-Instruct**. The system crawls fact-check articles from FullFact.org, processes multimodal data (text + blurred claim images), retrieves external evidence via web search, and uses a fine-tuned VLM to verify claims.

## Tech Stack
- **Primary VLM**: Qwen/Qwen2-VL-7B-Instruct (QLoRA fine-tuned, 4-bit quantization)
- **Query Gen Model**: Qwen/Qwen2.5-1.5B (text-only, SFT fine-tuned)
- **Embedding Model**: all-MiniLM-L6-v2 (sentence-transformers, for hybrid reranking)
- **LLM Reasoning**: gpt-4o-mini (reasoning extraction & LLM-based reranking)
- **Framework**: PyTorch + HuggingFace Transformers + PEFT (LoRA)
- **Evaluation**: NLTK BLEU, rouge-score, sklearn metrics

## Architecture & Data Flow
```
FullFact crawl → parse → normalize → filter → download images → blur → extract reasoning (GPT)
    → convert to Qwen chat format → LoRA fine-tune Qwen2-VL
    → query generation (Qwen2.5-1.5B) → web search → BM25+embedding hybrid rerank
    → RAG inference (Qwen2-VL + retrieved evidence) → evaluate (ACC/BLEU/ROUGE/F1)
```

## Directory Structure Rules
- `src/` — Core library modules (crawler, processing, query_gen, retrieval, reasoning, utils)
- `config/` — YAML configuration files (config.yaml, retrieval_config.yaml)
- `data/` — All datasets, images, retrieval results, inference results
- `Qwen2-VL/` — Self-contained fine-tuning workspace (training scripts, data, adapters, evaluation)
- `InstructBlip/` — Legacy InstructBLIP approach (deprecated, kept for reference)
- `scripts/` — Analysis scripts
- Top-level `.py` files — CLI entry points (main.py, run_inference_with_context.py, etc.)

## Key File Formats
- `.jsonl` — Line-delimited JSON for datasets and retrieval results
- `.json` — Qwen chat-format training data, inference results, evaluation outputs
- Image naming: `blur_<sha256_hex>_<index>.png` in `data/blurred_images_full/`
- LoRA adapters: `Qwen2-VL/output_qwen_lora_*/` directories

## Dataset Pipeline (Sequential)
```
fullfact_data_full.jsonl      (raw crawled data)
  → parsed_full.jsonl         (structured: claim, claim_id, verdict, justification, evidence)
  → parsed_full_filtered.jsonl (with valid images only)
  → full_fact_image_processed.jsonl (repaired images)
  → labeled_processed_full.jsonl (binary_label added)
  → fullfact_with_reasoning.jsonl (GPT-extracted core reasoning, final dataset)
```

## Qwen Chat Data Format
```json
{
  "messages": [
    {"role": "user", "content": [
      {"type": "image", "image": "../data/blurred_images_full/blur_<hash>_0.png"},
      {"type": "text", "text": "Claim: <claim text>\n..."}
    ]},
    {"role": "assistant", "content": [
      {"type": "text", "text": "<verdict>. <reasoning>"}
    ]}
  ]
}
```

## RAG Context Format (used in inference and RAG training data)
```
=== Retrieved Evidence ===
[Source 1] (official, relevance: 0.95)
Title: ...
Content: ...
URL: ...

[Source 2] (news, relevance: 0.85)
...

=== Claim to Verify ===
Claim: <claim text>
Based on the evidence above and the image (if provided), determine the truthfulness...
```

## Key Constants & Thresholds
| Constant | Value | Where |
|---|---|---|
| Image pixels | min 256×256, max 1280×1280 | Processor config |
| Max new tokens | 512 | Generation |
| Repetition penalty | 1.2 | Generation |
| LoRA r/alpha | 16/32 | Training |
| Max text length | 512 (processing), 1024 (basic train), 2048 (RAG train) | Various |
| Context max chars | 1500 | Inference prompt |
| Rerank top_k | 10 | retrieval_config.yaml |
| Inference top_k | 3 | Sources in prompt |
| Rerank weights | relevance=0.6, credibility=0.3, recency=0.1 | retrieval_config.yaml |
| Train split | 0.8/0.1/0.1 | config.yaml |
| Random seed | 42 | Everywhere |

## Coding Conventions
1. **Lazy imports** for heavy ML dependencies (torch, transformers) — wrap in `_ensure_dependencies()` or conditional import
2. **Config-driven** — read settings from `config/*.yaml` via `src.utils.config_loader`, with fallback defaults
3. **JSONL I/O** — always use `encoding='utf-8'`, add `errors='replace'` for robustness, wrap `json.loads()` in try/except per line
4. **Image paths** — store as relative paths in data JSONs (`../data/blurred_images_full/...`), convert to absolute `file://` URIs at load time in `sanitize_messages()`
5. **claim_id extraction** — from image filename via regex `blur_([a-f0-9]+)_`; this SHA256 hash is the primary key for matching across datasets
6. **Multi-level fallback** for image paths: relative → absolute → project root → brute-force search
7. **Error handling** — emoji-prefixed messages in CLI (`✅`, `❌`, `🔥`), graceful skip for corrupt data, `*_AVAILABLE` flags for optional dependencies
8. **Factory pattern** — `create_inference_pipeline()`, `create_default_config()` for object construction
9. **Dataclasses** — for structured data (`RetrievedContext`)
10. **Type hints** — use throughout, especially in `src/` modules

## Verdict Categories
- **Binary**: True, False
- **Extended**: True, False, Misleading, Mixed, Unverifiable
- Extraction: regex-based from model output text via `extract_verdict()` (startswith + pattern matching)

## LoRA Adapter Variants (in Qwen2-VL/)
| Directory | Description |
|---|---|
| `output_qwen_lora_1` | Baseline, basic prompt, all modules |
| `output_qwen_lora_with_prompt_all` | Enhanced prompt with rules, all modules |
| `output_qwen_lora_with_prompt_qv` | Enhanced prompt, q/v_proj only |
| `output_qwen_lora_with_penalty_all` | With repetition penalty, all modules |
| `output_qwen_lora_with_penalty_qv` | With repetition penalty, q/v_proj only |
| `output_qwen_lora_rag` | RAG-aware training (70% with context) |

## When Editing This Project
- **Adding new pipeline stages**: Add function in `src/`, register as task in `main.py`
- **New training config**: Modify `train_qwen_vl_rag.py` args, data in `Qwen2-VL/data_qwen/`
- **Evaluation changes**: Edit `evaluate_inference_results.py`, keep BLEU/ROUGE + classification metrics
- **Retrieval tuning**: Edit `config/retrieval_config.yaml` weights/thresholds
- **New data format**: Follow existing Qwen chat format, use `convert_to_qwen_vl.py` as template
- **Server deployment**: Project runs on Linux (`/mnt/scratch/users/sgrma10/pythonProject/`), developed on Windows — watch for path separators
- **PIL truncated images**: Always set `ImageFile.LOAD_TRUNCATED_IMAGES = True` in training scripts
- **Memory management**: Use `del model; gc.collect(); torch.cuda.empty_cache()` when switching models

## Common Commands
```bash
# Data pipeline
python main.py fetch_urls
python main.py spider
python main.py parse
python main.py normalize_labels
python main.py filter
python main.py download_images
python main.py process_image
python main.py extract_reasoning

# Generate RAG training data
python Qwen2-VL/build_rag_training_data.py --context-ratio 0.7

# Train
cd Qwen2-VL
python train_qwen_vl_rag.py --output-dir ./output_qwen_lora_rag

# Inference (with comparison)
python run_inference_with_context.py --compare --with-images \
  --test-data Qwen2-VL/data_qwen/test_qwen_with_prompt.json \
  --lora-adapter Qwen2-VL/output_qwen_lora_rag

# Evaluate
python evaluate_inference_results.py --results-dir data/inference_results/ \
  --ground-truth data/fullfact_dataset/fullfact_with_reasoning.jsonl
```
