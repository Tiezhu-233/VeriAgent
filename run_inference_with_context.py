#!/usr/bin/env python
"""
Run inference with retrieved context for claim verification.

This script loads retrieval results and uses them as context for the fine-tuned
Qwen2-VL model to perform claim verification with RAG-based reasoning.

Usage:
    python run_inference_with_context.py --retrieval-results data/retrieval_results/retrieval_results.jsonl
    # 对比有/无上下文的效果
    python run_inference_with_context.py --compare --limit 74
    # 指定LoRA模型
    python run_inference_with_context.py --lora-adapter Qwen2-VL/output_qwen_lora_with_prompt_all
    python run_inference_with_context.py --retrieval-results data/retrieval_results/retrieval_results.jsonl --with-images
    python run_inference_with_context.py --retrieval-results data/retrieval_results/retrieval_results.jsonl --no-context
"""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.reasoning.inference import (
    ContextAwareInference,
    RAGInferencePipeline,
    create_inference_pipeline
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run inference with retrieved context for claim verification"
    )
    
    parser.add_argument(
        "--retrieval-results",
        type=str,
        default="data/retrieval_results/retrieval_results.jsonl",
        help="Path to retrieval results JSONL file"
    )
    
    parser.add_argument(
        "--test-data",
        type=str,
        default=None,
        help="Path to test data JSON file (for image-based inference)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default="data/inference_results/inference_with_context.json",
        help="Path to save inference results"
    )
    
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen2-VL-7B-Instruct",
        help="Base model path"
    )
    
    parser.add_argument(
        "--lora-adapter",
        type=str,
        default="Qwen2-VL/output_qwen_lora_with_prompt_all",
        help="Path to LoRA adapter (fine-tuned weights)"
    )
    
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top sources to include in context"
    )
    
    parser.add_argument(
        "--no-context",
        action="store_true",
        help="Disable retrieval context (baseline inference)"
    )
    
    parser.add_argument(
        "--with-images",
        action="store_true",
        help="Run inference with images from test data"
    )
    
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of samples to process"
    )
    
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare with and without context"
    )
    
    parser.add_argument(
        "--skip-lora",
        action="store_true",
        help="Skip loading LoRA adapter (use base model only)"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Validate paths
    if not os.path.exists(args.retrieval_results):
        print(f"Error: Retrieval results not found: {args.retrieval_results}")
        sys.exit(1)
    
    # Determine test data path (fullfact_with_reasoning.jsonl for image lookup)
    test_data_path = args.test_data
    if args.with_images and not test_data_path:
        # Default: use fullfact_with_reasoning.jsonl as image source
        default_fullfact_path = "data/fullfact_dataset/fullfact_with_reasoning.jsonl"
        if os.path.exists(default_fullfact_path):
            test_data_path = default_fullfact_path
        else:
            print("Warning: --with-images specified but fullfact_with_reasoning.jsonl not found")
    
    # Handle --skip-lora flag
    lora_adapter = None if args.skip_lora else args.lora_adapter
    
    print("=" * 60)
    print("RAG Inference with Retrieved Context")
    print("=" * 60)
    print(f"Retrieval results: {args.retrieval_results}")
    print(f"Base model: {args.base_model}")
    print(f"LoRA adapter: {lora_adapter if lora_adapter else '(none - using base model)'}")
    print(f"Use context: {not args.no_context}")
    print(f"Top-K sources: {args.top_k}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    
    if args.compare:
        # Run comparison: with and without context
        print("\n>>> Running comparison: WITH context vs WITHOUT context\n")
        
        # With context
        print("--- Running WITH context ---")
        pipeline_with = create_inference_pipeline(
            retrieval_results_path=args.retrieval_results,
            base_model_path=args.base_model,
            lora_adapter_path=lora_adapter,
            test_data_path=test_data_path,
            output_path=args.output.replace('.json', '_with_context.json'),
            use_context=True,
            top_k_sources=args.top_k
        )
        
        if args.with_images and test_data_path:
            results_with = pipeline_with.run_inference_with_images(
                base_dir=os.path.dirname(test_data_path)
            )
        else:
            results_with = pipeline_with.run_inference_on_retrieval_results()
        
        pipeline_with.save_results(results_with)
        
        # Without context
        print("\n--- Running WITHOUT context ---")
        pipeline_without = create_inference_pipeline(
            retrieval_results_path=args.retrieval_results,
            base_model_path=args.base_model,
            lora_adapter_path=lora_adapter,
            test_data_path=test_data_path,
            output_path=args.output.replace('.json', '_without_context.json'),
            use_context=False,
            top_k_sources=0
        )
        
        # Reuse loaded model
        pipeline_without.inference.model = pipeline_with.inference.model
        pipeline_without.inference.processor = pipeline_with.inference.processor
        pipeline_without.inference._loaded = True
        
        if args.with_images and test_data_path:
            results_without = pipeline_without.run_inference_with_images(
                base_dir=os.path.dirname(test_data_path)
            )
        else:
            results_without = pipeline_without.run_inference_on_retrieval_results()
        
        pipeline_without.save_results(results_without)
        
        print("\n>>> Comparison complete!")
        
    else:
        # Single run
        pipeline = create_inference_pipeline(
            retrieval_results_path=args.retrieval_results,
            base_model_path=args.base_model,
            lora_adapter_path=lora_adapter,
            test_data_path=test_data_path,
            output_path=args.output,
            use_context=not args.no_context,
            top_k_sources=args.top_k
        )
        
        # Load model
        pipeline.inference.load_model()
        
        # Run inference
        if args.with_images and test_data_path:
            results = pipeline.run_inference_with_images(
                base_dir=os.path.dirname(test_data_path)
            )
        else:
            results = pipeline.run_inference_on_retrieval_results()
        
        # Apply limit if specified
        if args.limit:
            results = results[:args.limit]
        
        # Save results
        pipeline.save_results(results)
    
    print("\n✅ Inference complete!")


if __name__ == "__main__":
    main()
