#!/usr/bin/env python
"""
运行检索管道的脚本
从 test_predictions.jsonl 读取查询,执行外部检索并过滤重排

Usage:
    python run_retrieval.py --input test_predictions.jsonl --output results.jsonl
    python run_retrieval.py --config config/retrieval_config.yaml
"""
import os
import sys
import argparse
import logging
import yaml
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 加载 .env 文件
from dotenv import load_dotenv
load_dotenv(project_root / ".env")

from src.retrieval.pipeline import RetrievalPipeline, create_default_config


def load_config_with_env(config_path: str) -> dict:
    """加载配置文件并替换环境变量"""
    with open(config_path, "r", encoding="utf-8") as f:
        config_str = f.read()
    
    # 替换 ${VAR} 格式的环境变量
    import re
    env_pattern = re.compile(r'\$\{(\w+)\}')
    
    def replace_env(match):
        var_name = match.group(1)
        return os.environ.get(var_name, match.group(0))
    
    config_str = env_pattern.sub(replace_env, config_str)
    
    return yaml.safe_load(config_str)


def main():
    parser = argparse.ArgumentParser(description="Run retrieval pipeline")
    
    parser.add_argument(
        "--input", "-i",
        type=str,
        default="./src/query_gen/data/query_gen_splits/test_predictions.jsonl",
        help="Input predictions JSONL file"
    )
    
    parser.add_argument(
        "--output", "-o", 
        type=str,
        default="./data/retrieval_results/retrieval_results.jsonl",
        help="Output results JSONL file"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default="./config/retrieval_config.yaml",
        help="Config YAML file"
    )
    
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Don't fetch full page content, only use search snippets"
    )
    
    parser.add_argument(
        "--limit", "-n",
        type=int,
        default=None,
        help="Limit number of items to process (for testing)"
    )
    
    parser.add_argument(
        "--strategy",
        type=str,
        choices=["bm25", "embedding", "hybrid"],
        default=None,
        help="Override reranking strategy"
    )
    
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Verbose logging"
    )
    
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Don't resume from previous run, overwrite existing output"
    )
    
    args = parser.parse_args()
    
    # 设置日志
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    # 加载配置
    if Path(args.config).exists():
        logger.info(f"Loading config from {args.config}")
        config = load_config_with_env(args.config)
        
        # 转换为pipeline需要的格式
        pipeline_config = {
            "search": config.get("search", {}),
            "fetch": config.get("fetch", {}),
            "rerank": config.get("rerank", {}),
            "output_dir": config.get("output", {}).get("output_dir", "./data/retrieval_results"),
            "num_results": config.get("run", {}).get("num_results", 10),
            "fetch_content": config.get("run", {}).get("fetch_content", True),
            "max_fetch_candidates": config.get("run", {}).get(
                "max_fetch_candidates",
                config.get("run", {}).get("num_results", 10)
            ),
            "snippet_fallback": config.get("run", {}).get("snippet_fallback", True)
        }
    else:
        logger.info("Using default config")
        pipeline_config = create_default_config()
    
    # 应用命令行参数覆盖
    if args.no_fetch:
        pipeline_config["fetch_content"] = False
    
    if args.strategy:
        pipeline_config["rerank"]["strategy"] = args.strategy
    
    # 检查输入文件
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error(f"Input file not found: {args.input}")
        sys.exit(1)
    
    # 创建输出目录
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 创建管道
    logger.info("Initializing retrieval pipeline...")
    pipeline = RetrievalPipeline(pipeline_config)
    
    # 加载预测
    logger.info(f"Loading predictions from {args.input}")
    predictions = pipeline.load_predictions(str(input_path))
    
    # 限制数量(用于测试)
    if args.limit:
        predictions = predictions[:args.limit]
        logger.info(f"Limited to {args.limit} items")
    
    # 如果不续传,删除旧文件
    if args.no_resume and output_path.exists():
        output_path.unlink()
        logger.info(f"Deleted existing output file")
    
    # 运行
    logger.info(f"Processing {len(predictions)} items...")
    results = pipeline.process_batch(predictions, str(output_path), resume=not args.no_resume)
    
    # 统计
    success_count = sum(1 for r in results if r.status == "success")
    error_count = sum(1 for r in results if r.status == "error")
    
    logger.info(f"Done! Success: {success_count}, Errors: {error_count}")
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
