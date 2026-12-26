# VeriAgent 2.0

VeriAgent checks claims against web pages, a frozen corpus or supplied evidence. Its ReAct loop, Qwen2-VL and LoRA clients, and standalone retrieval pipeline share an ID-based data loader and evidence checks.

[中文验收记录](docs/cases/README.md) · [本地演示页](docs/index.html#replay) · [Replay fixtures](tests/fixtures/) · [API](#local-api)

## Offline quick start

Use Python 3.10 or later in a clean virtual environment. Run these commands at the repository root. The examples use synthetic claims and recorded actions. They need no API key, model weights or GPU.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q tests
python run_agent_fact_check.py --dry-run --limit 10
python examples/replay.py
python run_agent_fact_check.py --config config/profiles/replay.yaml --input tests/fixtures/cases.jsonl --output runs/demo/results.jsonl --resume
python evaluate_inference_results.py --manifest tests/fixtures/manifest.json --results runs/demo/results.jsonl --strict
python scripts/run_benchmark.py --config config/benchmarks/replay.yaml --split val --resume
```

Open `docs/index.html#replay` to inspect the five cases. `python examples/replay.py --refresh-page` regenerates the static data. A missing replay response stops the run with `replay_miss`. The separate timeout fixture intentionally returns a nonzero exit code.

A run owns its output directory. Use a fresh directory for a new experiment. Add `--resume` to reuse completed IDs with an identical manifest, or `--retry-failed` to retain the old attempt and run a failed case again. Look for `manifest.json`, `results.jsonl`, `summary.json` and `traces/<run_id>.jsonl`. Treat these files as private. They may contain local paths, source URLs and cited text. The trace omits prompts, raw model output and page bodies.

## Configuration

The base install provides YAML, validation and replay. Add only the extras you use.

| Extra | Purpose |
|---|---|
| `retrieval` | HTTP search and page extraction |
| `local-vlm` | Qwen2-VL, PyTorch, PEFT, Accelerate, QueryGen and vision utilities |
| `remote` | OpenAI-compatible endpoints with explicit vision support |
| `embedding` | Optional sentence-transformers scoring |
| `vision` | Image processing and OCR. Install the Tesseract executable separately. |
| `data` | Collection and preprocessing |
| `metrics` | Optional historical BLEU and ROUGE helpers in `src/evaluation/text.py` |
| `api` | FastAPI, Uvicorn and image uploads |

Export the variables in `.env.example` in the process environment. The YAML loader also resolves simple `NAME=value` entries in a local `.env`. Never commit live credentials. If previous values were genuine, revoke and rotate them and inspect provider activity. Removing values from the current files leaves previous commits intact.

Paths in runtime YAML resolve from the project or its declared `root`. An input-specific image root is available as `input.root`. Explicit CLI values take precedence. Choose `required`, `optional` or `disabled` for `input.image_policy`. The manifest distinguishes declared images, readable files and images actually passed to the model.

## Live execution

The following commands can download weights and transmit claim text to search services. Prepare authorized inputs first. For private material, use an offline corpus and a local model. An image-capable remote model receives image data only if configured for vision. The gallery lookup is local.

```bash
python -m pip install -e ".[local-vlm,retrieval,vision]"
python run_agent_fact_check.py --config config/profiles/local.yaml --limit 1 --output runs/base/results.jsonl
python run_agent_fact_check.py --config config/agent_config.yaml --limit 10 --output runs/adapted/results.jsonl
```

The base profile uses Qwen2-VL and DuckDuckGo. Set `--base-model` to a local model directory as needed. The adapted profile requires `TAVILY_API_KEY`, the LoRA weights under `Qwen2-VL/output_qwen_lora_with_penalty_all` and QueryGen weights under `src/query_gen/qwen25-1p5b-querygen-text-sft`. A tokenizer or adapter configuration alone is insufficient. Use `--lora-adapter none` and set `query_engine.model_dir` to null for a base model with rule expansion. Missing requested adapters fail explicitly.

The default input `Qwen2-VL/data_qwen/test_qwen.json` contains 138 records. Historical image paths resolve under `data/blurred_images_full`. Supply the matching authorized images for multimodal runs. Legacy `--test-data` remains an alias for `--input` on the agent runner. `--dry-run` validates the selection without model initialization or retrieval.

## Retrieval and comparisons

```bash
python run_retrieval.py --config config/retrieval_config.yaml --limit 10 --output runs/search/results.jsonl
python run_inference_with_context.py --retrieval-results runs/search/results.jsonl --test-data Qwen2-VL/data_qwen/test_qwen.json --with-images --compare --limit 10 --output runs/rag/results.json
python run_inference_with_context.py --given-evidence --test-data Qwen2-VL/data_qwen/test_qwen_rag.json --limit 10 --output runs/given/results.json
```

The comparison selects the same IDs before loading a shared model. The standalone retriever retains source snapshots for checking offsets. Treat retrieval files containing page text as restricted data. Prebuilt RAG sources can include the annotation article. Always report that setting separately. Independent runs exclude Full Fact by default and can exclude additional URLs or near-duplicate text. An explicit `as_of` requires dated evidence.

- `no_retrieval` preserves the raw classification. A publication attempt without any verification is marked `failed / classification_only`. The benchmark scores that raw label separately.
- `single_rag` makes one model decision with no follow-up. `direct` can request one bounded follow-up. `react` and `react_rag` accept structured actions.
- `planner_enabled`, `cross_round_rerank` and `vision_lookup` are independent switches. A definitive result needs an exact quotation from a visible passage or dated image provenance. Human review is still needed for entailment.
- Use `--strict` with an explicit ground-truth manifest. Missing, extra, duplicate, cancelled, failed and unparseable records block a complete report. For unlabeled inputs pass a separate reference file with `--ground-truth` on the agent runner. Use `python evaluate_inference_results.py --results-dir runs/demo --strict` to check the selected IDs against the run's saved reference and checksum. The three-class macro-F1 denominator is fixed. `Mixture` stays distinct. All ratios are fractions.

## Data preparation

Versioned collection outputs default to `data/v2/`. Keep historical files read-only. Inspect dependencies with `python main.py --dry-run` or `python main.py parse --dry-run`. Missing prerequisites cause a nonzero exit. Run the following stages in order with `python main.py <stage>`.

```text
fetch_urls → spider → parse → filter → download_images → process_image
→ normalize_labels → extract_reasoning
```

The final step calls an external model. Model label suggestions are stored separately for review. Inspect the quarantine, text-only list, image masks and label changes before releasing a dataset. Configure a new output directory in `config/config.yaml` for each data version.

```bash
python scripts/build_manifest.py --input Qwen2-VL/data_qwen/train_qwen.json --split train --output runs/splits/train.json
python scripts/build_manifest.py --input Qwen2-VL/data_qwen/test_qwen.json --split test --output runs/splits/test.json
python scripts/audit_splits.py runs/splits/train.json runs/splits/test.json --output runs/splits/audit.json
python scripts/prepare_review.py
```

Use `--generate-ids` only for offline conversion of records without IDs. It freezes a file-specific mapping. `scripts/export_qwen_variants.py` takes a frozen manifest, a JSONL source map with `claim_id` and `sources` containing title, text and URL, and a new output directory. Review overlapping events and near-duplicate images before training.

For the independent benchmark, prepare dated records with `as_of`, verified event groups and a frozen manifest under `data/v2/manifests/{val,test}.json`. Each line in `data/v2/independent/corpus.jsonl` needs `url`, `published_at` and `text`. Supply a licensed gallery in the format of `tests/fixtures/gallery.json` for group E. The manual GPU workflow expects preinstalled backends and the same layout under `/mnt/veriagent`.

```bash
python scripts/run_benchmark.py --config config/benchmarks/independent.yaml --split val
```

## Local API

Use one server process per SQLite file. Set `VERIAGENT_API_KEYS` to a comma-separated list of private, high-entropy tokens in the process environment. Each token owns its jobs and images. The default profile uses recorded responses for the exact demo input. Set `VERIAGENT_CONFIG` to switch profiles.

```bash
python -m pip install -e ".[api]"
python -m uvicorn src.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

Alternatively run `docker compose up --build` with the token variable set. The demo image contains API dependencies and synthetic fixtures. Local GPU serving requires additional dependencies and mounted weights.

```bash
curl -H "Authorization: Bearer $VERIAGENT_API_KEYS" -H 'Idempotency-Key: archive-1' -H 'Content-Type: application/json' -d '{"claim":"The archive opened in 2018.","as_of":"2025-01-01","mode":"react_rag"}' http://127.0.0.1:8000/v1/checks
```

The curl example assumes a single token. Read `GET /v1/checks/{job_id}` and `GET /v1/checks/{job_id}/events?after=0&limit=100` with the same bearer token. Cancel with `POST /v1/checks/{job_id}/cancel`. Upload an authorized PNG, JPEG or WebP through the multipart `file` field on `POST /v1/images` and pass its returned `image_id`. Storage is local and persistent. Use `/health/live` and `/health/ready` for process and backend checks.

## Historical work

[Original project video](https://github.com/user-attachments/assets/5dd50713-08e2-459a-bf6e-4b5e412e93de) · [Historical LoRA results](docs/index.html#results)

The old 138-sample LoRA comparison and the ordinary RAG reports predate these controls. See [the verification record](docs/cases/README.md) for the scope of current measurements. The repository builds on Full Fact, Qwen, Transformers, PEFT and the earlier InstructBLIP experiments. No project license file is included.
