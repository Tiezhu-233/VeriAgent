Below is a cleaned and correctly nested Markdown version. Key fixes: closed the `Project Structure` code block, restored proper section boundaries, standardized lists, and added missing sections referenced in the Table of Contents (as placeholders you can fill later).

````markdown
# FullFact Multimodal Fact-Checking Project

[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)](https://pytorch.org/)

This is a comprehensive multimodal fact-checking project designed to automate the verification of news claims. The pipeline collects data from **FullFact.org**, processes multimodal information (text + images), enhances dataset quality using LLM-based reasoning extraction, and fine-tunes the **InstructBLIP** model for automated misinformation detection.

## Table of Contents

- [Introduction](#introduction)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
  - [1. Data Collection](#1-data-collection-crawler)
  - [2. Data Processing](#2-data-processing)
  - [3. Reasoning Extraction](#3-reasoning-extraction)
  - [4. Model Training](#4-model-training)
- [Acknowledgements](#acknowledgements)

---

## Introduction

This project aims to verify the veracity of news claims using deep learning techniques. The system first scrapes fact-checks from FullFact, extracting the **Claim**, **Verdict**, **Justification**, and relevant **Image Evidence**. It then processes this data through a cleaning and image repair pipeline. Finally, the project utilizes LoRA (Low-Rank Adaptation) to fine-tune the **InstructBLIP (Vicuna-7b)** model, enabling it to assess claims based on multimodal evidence.

## Features

- **Automated Crawler**: Scrapes URLs, parses structured `ClaimReview` data, and extracts article text and images from FullFact.
- **Multimodal Processing**: Includes tools for image downloading, filtering, repairing corrupted images, and resizing.
- **LLM Reasoning Enhancement**: Integrates OpenAI GPT-4o to extract "Core Reasoning" from raw texts, improving the quality of training data.
- **Efficient Fine-Tuning**: Supports LoRA/Q-LoRA fine-tuning for InstructBLIP using HuggingFace Transformers and PEFT.
- **Modular Design**: All tasks are managed through a unified entry point `main.py` with configuration separated from code.

---

## Project Structure

```text
tiezhun-fyp/
├── config/
│   └── config.yaml                 # Global configuration (paths, crawler settings, hyperparameters)
├── data/                           # Data storage (created automatically or manually)
│   ├── all_urls.txt                # List of target URLs
│   └── fullfact_dataset/           # Dataset JSONL files
├── InstructBlip/                   # Model training scripts
│   ├── convert_to_instructblip.py  # Format conversion script
│   └── train_instructblip.py       # Training script
├── src/
│   ├── crawler/                    # Crawler modules (fetch_urls, spider)
│   ├── processing/                 # Data processing (image_download, filter, normalize, etc.)
│   └── utils/                      # Utilities (config_loader)
├── main.py                         # Main CLI entry point
├── requirements.txt                # Project dependencies
└── README.md                       # Documentation
````

---

## Installation

It is recommended to use Conda to create an isolated environment:

1. **Create Environment**

   ```bash
   conda create -n fyp python=3.10
   conda activate fyp
   ```

2. **Install Dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   *Note: Ensure you install the correct version of PyTorch for your CUDA version.*

3. **Configure API Keys (Optional)**
   If running the reasoning extraction step (`extract_reasoning`), ensure your OpenAI API key is set in environment variables or your configuration.

---

## Configuration

All key parameters are defined in `config/config.yaml`. Please check the following before running:

* **Paths (`paths`)**: Verify `data_root` and the output paths for `.jsonl` files.
* **Crawler (`crawler`)**: Adjust `delay` (request interval) and `user_agent` to avoid blocking.
* **Training (`train`)**: Define `batch_size`, `learning_rate`, `base_model` (default: `Salesforce/instructblip-vicuna-7b`), and LoRA settings.

---

## Usage

### 1. Data Collection (Crawler)

> TODO: Add command examples for crawling and URL list generation.

### 2. Data Processing

> TODO: Add command examples for image download, filtering, repair, and resizing.

### 3. Reasoning Extraction

> TODO: Add command examples for GPT-based reasoning extraction, plus required env vars.

### 4. Model Training

> TODO: Add command examples for format conversion and LoRA fine-tuning.

---

## Acknowledgements

> TODO: Add credits for FullFact, HuggingFace, PEFT, and any datasets/tools used.

```
```
