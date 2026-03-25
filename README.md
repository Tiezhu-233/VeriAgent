# VeriAgent

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Status](https://img.shields.io/badge/status-experimental-orange)
![Research](https://img.shields.io/badge/focus-multimodal%20fact--checking-green)

VeriAgent is a research-oriented multimodal fact-checking project for verifying news claims and public statements with retrieval, vision-language models, and agentic tool use.

The codebase combines several workflows that were developed over time:

- FullFact data collection and preprocessing
- image downloading, repair, and label normalization
- query generation and evidence retrieval
- retrieval-augmented multimodal inference with Qwen2-VL
- a ReAct-style fact-checking agent with tool calling
- evaluation and experiment comparison scripts

VeriAgent is best viewed as an experimental pipeline rather than a packaged product. It is designed for iteration, ablation studies, and end-to-end fact-checking experiments.

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Repository Layout](#repository-layout)
- [Installation](#installation)
- [Configuration](#configuration)
- [Quick Start](#quick-start)
- [Typical Workflow](#typical-workflow)
- [Security Note](#security-note)
- [Project Status](#project-status)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

## Overview

The repository currently supports three main execution paths:

1. Data pipeline: collect and preprocess FullFact-based fact-checking data
2. Retrieval + inference pipeline: retrieve external evidence and run multimodal claim verification
3. Agent pipeline: run a multi-turn fact-checking agent that can search, fetch evidence, inspect images, and submit a verdict

## Key Features

- Multimodal fact-checking with text and image inputs
- Retrieval pipeline with search, content fetching, snippet fallback, and reranking
- Agent tools for `web_search`, `fetch_page_content`, `verify_image`, and `submit_verdict`
- Optional query expansion and reranking via the agent query engine
- Support for Qwen2-VL-based inference and LoRA adapters
- Evaluation utilities for accuracy, F1, BLEU, ROUGE, and experiment comparison

## Repository Layout

```text
VeriAgent/
|-- config/
|   |-- agent_config.yaml
|   |-- config.yaml
|   |-- prompts.yaml
|   `-- retrieval_config.yaml
|-- data/
|   |-- fullfact_dataset/
|   |-- retrieval_results/
|   `-- inference_results/
|-- src/
|   |-- agent/        # ReAct-style fact-checking agent and tool interfaces
|   |-- crawler/      # FullFact URL discovery and crawling
|   |-- processing/   # dataset cleaning, image processing, reasoning extraction
|   |-- query_gen/    # query generation training and inference
|   |-- reasoning/    # retrieval-augmented inference
|   |-- retrieval/    # search, fetching, filtering, reranking
|   `-- utils/
|-- InstructBlip/     # legacy / earlier multimodal training utilities
|-- Qwen2-VL/         # Qwen2-VL training and data conversion scripts
|-- main.py
|-- run_retrieval.py
|-- run_inference_with_context.py
|-- run_agent_fact_check.py
`-- evaluate_inference_results.py
```

## Installation

Python `3.10` is a practical default for this repository.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

If you plan to run local multimodal models, install the correct CUDA-compatible versions of PyTorch and related dependencies for your machine.

## Configuration

Primary configuration files:

- `config/config.yaml`: legacy data collection, processing, and training settings
- `config/retrieval_config.yaml`: search engines, page fetching, reranking, and retrieval output
- `config/agent_config.yaml`: agent loop behavior, model paths, search settings, and query engine configuration

Store secrets in a local `.env` file where possible:

```env
OPENAI_API_KEY=...
TAVILY_API_KEY=...
GOOGLE_API_KEY=...
GOOGLE_CX=...
BING_API_KEY=...
```

Notes:

- `run_retrieval.py` loads `.env` and resolves `${VAR}` placeholders from YAML
- `run_agent_fact_check.py` also attempts to load a project-level `.env`
- review config files before publishing the repository, especially if they currently contain plaintext credentials

## Quick Start

### Data Collection and Preprocessing

The legacy data pipeline is exposed through `main.py`:

```bash
python main.py fetch_urls
python main.py spider
python main.py normalize_labels
python main.py filter
python main.py download_images
python main.py process_image
python main.py extract_reasoning
```

These commands build progressively processed FullFact-derived datasets, images, and reasoning-enhanced outputs.

### Retrieval Pipeline

Run external evidence retrieval from prediction or query-generation outputs:

```bash
python run_retrieval.py --config config/retrieval_config.yaml
python run_retrieval.py --input path\to\test_predictions.jsonl --output data\retrieval_results\retrieval_results.jsonl
python run_retrieval.py --limit 20 --strategy hybrid --verbose
```

This workflow supports:

- multi-engine web search
- full-page content fetching
- snippet fallback when fetching fails
- BM25, embedding-based, or hybrid reranking

### Retrieval-Augmented Inference

Run multimodal claim verification with retrieved evidence:

```bash
python run_inference_with_context.py --retrieval-results data/retrieval_results/retrieval_results.jsonl
python run_inference_with_context.py --compare --limit 74
python run_inference_with_context.py --with-images --test-data Qwen2-VL/data_qwen/test_qwen.json
python run_inference_with_context.py --skip-lora --no-context
```

This stage injects retrieved evidence into the prompt and runs inference with `Qwen/Qwen2-VL-7B-Instruct` or a configured LoRA adapter.

### Agent-Based Fact-Checking

The most representative VeriAgent workflow is the tool-using fact-checking agent:

```bash
python run_agent_fact_check.py
python run_agent_fact_check.py --config config/agent_config.yaml
python run_agent_fact_check.py --limit 10
python run_agent_fact_check.py --with-images
python run_agent_fact_check.py --test-data Qwen2-VL/data_qwen/test_qwen.json
python run_agent_fact_check.py --lora-adapter none
```

Agent outputs are written by default to `data/inference_results/agent_results.json`.

### Evaluation

Compare experiment outputs and generate reports:

```bash
python evaluate_inference_results.py --results-dir data/inference_results
python evaluate_inference_results.py --file1 data/inference_results/inference_with_context.json --file2 data/inference_results/inference_without_context.json
python evaluate_inference_results.py --ground-truth data/fullfact_dataset/fullfact_with_reasoning.jsonl
```

The evaluation script can compute:

- accuracy
- macro and weighted F1
- class distributions
- BLEU and ROUGE
- pairwise comparison reports across experiment settings

## Typical Workflow

For most users, the most practical reading and execution order is:

1. Start with `run_agent_fact_check.py`
2. Review `config/agent_config.yaml`
3. Inspect `src/agent/` and `src/retrieval/`
4. Use `run_retrieval.py` to debug evidence quality
5. Use `run_inference_with_context.py` for controlled model comparisons
6. Return to `main.py`, `src/processing/`, `Qwen2-VL/`, and `InstructBlip/` when working on dataset construction or older training paths

## Security Note

This repository appears to include configuration patterns for API-backed services. Before sharing it publicly:

- remove any plaintext API keys from tracked files
- rotate any credentials that may already have been exposed
- keep secrets in `.env` or another local secret manager

## Project Status

VeriAgent is an active experimental codebase. Some modules reflect earlier project stages, and naming conventions are not fully uniform across the repository. Expect a mixture of current pipelines and historical scripts.

## Contributing

Contributions are welcome, especially in the following areas:

- retrieval quality improvements
- evaluation reproducibility
- configuration cleanup
- documentation and onboarding
- security hardening for secrets and config handling

If you plan to contribute, a good starting point is:

1. Open an issue describing the bug, experiment, or proposed improvement
2. Keep changes scoped to a single pipeline or module where possible
3. Include the exact command used for verification when relevant
4. Avoid committing secrets, API keys, or machine-specific paths

At the moment there is no dedicated `CONTRIBUTING.md`, so this section serves as the lightweight contribution guide.

## Citation

If you use this repository in academic work, please cite it as software for now.

```bibtex
@software{veriagent,
  title = {VeriAgent: A Multimodal Fact-Checking Research Pipeline},
  author = {Tiezhu-233},
  year = {2026},
  url = {https://github.com/Tiezhu-233/VeriAgent}
}
```

If you later publish a paper associated with this repository, replace this section with the official citation.

## License

No license file is currently included in the repository.

Until a license is added, default copyright restrictions apply. If you intend to make the project broadly reusable, adding a standard open-source license such as MIT, Apache-2.0, or GPL-3.0 would be a good next step.

## Roadmap

Useful future improvements for turning this into a cleaner open-source repository include:

- dataset provenance and license notes
- reproducible training and evaluation tables
- clearer model setup instructions
- sample predictions and qualitative case studies
- dependency cleanup and configuration hardening

## Acknowledgements

This repository builds on or interfaces with:

- FullFact
- Hugging Face Transformers
- PEFT
- Qwen2-VL
- InstructBLIP
- Tavily, DuckDuckGo, and other retrieval tools
- NLTK and ROUGE evaluation tooling
