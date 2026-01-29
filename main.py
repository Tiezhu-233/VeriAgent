import sys
import os
import argparse
import logging

# ==========================================
# 1. 路径设置
# 将当前目录添加到 Python 搜索路径，确保能找到 src 包
# ==========================================
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


# ==========================================
# 2. 导入功能模块
# 使用延迟导入 (Lazy Import) 防止未运行的模块报错
# ==========================================

def run_fetch_urls():
    """ 对应: python src/crawler/fetch_all_urls.py """
    try:
        from src.crawler.fetch_all_urls import main as fetch_main
        print("🚀 [Step 1] Starting URL Fetcher...")
        fetch_main()
    except ImportError:
        print("❌ Error: Could not import 'src.crawler.fetch_all_urls'. Check if file exists.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")


def run_spider():
    """ 对应: python src/crawler/spider.py """
    try:
        from src.crawler.spider import main as spider_main
        print("🕷️ [Step 2] Starting Spider (Crawling Content)...")
        spider_main()
    except ImportError:
        print("❌ Error: Could not import 'src.crawler.spider'.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_parse():
    """
    对应: python src/utils/parse_fullfact_jsonl.py
    功能: 将原始的多行 JSON 转换为标准的单行 JSONL 格式
    """
    try:
        from src.processing.parse_fullfact_jsonl import main as parse_main
        print("🧹 [Step 2.5] Parsing Raw JSON Data...")
        parse_main()
    except ImportError:
        print("❌ Error: Could not import 'src.utils.parse_fullfact_jsonl'.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_download_images():
    """
    对应: python src/processing/image_download.py
    功能: 根据 parsed_full.jsonl 下载图片
    """
    try:
        from src.processing.image_download import main as download_main
        print("🖼️ [Step 2.8] Starting Image Downloader...")
        download_main()
    except ImportError:
        print("❌ Error: Could not import 'src.processing.download_images'. Ensure the file exists.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_process():
    """
    对应: python src/processing/image_process.py
    功能: 读取 fullfact_data.jsonl 并进行初步清洗/图片修复
    """
    try:
        # 注意：根据你的代码，image_process.py 的入口函数是 repair_all
        from src.processing.image_process import repair_all
        print("🛠️ [Step 3] Starting Dataset Processing (Parsing & Image Repair)...")
        repair_all()
    except ImportError:
        print("❌ Error: Could not import 'src.processing.process_image'.")
    except AttributeError:
        print("❌ Error: Could not find function 'repair_all' in image_process.py.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_normalize_labels():
    """
    对应: python src/processing/label_normalize.py
    功能: 解析 JSON 并生成二分类标签 (binary_label)
    注意：此步骤通常可以替代 run_parse，因为它同时也完成了 JSONL 的解析和输出
    """
    try:
        from src.processing.label_normalize import main as normalize_main
        print("🏷️ [Step 2.6] Normalizing Labels & Parsing...")
        normalize_main()
    except ImportError:
        print("❌ Error: Could not import 'src.processing.label_normalize'.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_filter():
    """
    对应: python src/processing/filter.py
    功能: 过滤掉没有图片的记录
    """
    try:
        from src.processing.filter import main as filter_main
        print("🔍 [Step 2.7] Filtering Records Without Images...")
        filter_main()
    except ImportError:
        print("❌ Error: Could not import 'src.processing.filter'.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")

def run_extract_reasoning():
    """
    对应: python src/processing/extract_core_reasoning_llm.py
    功能: 使用 LLM 提取核心推理过程
    """
    try:
        from src.processing.extract_core_reasoning_llm import main as extract_main
        print("🤖 [Step 4] Extracting Core Reasoning with LLM...")
        extract_main()
    except ImportError:
        print("❌ Error: Could not import 'src.processing.extract_core_reasoning_llm'.")
    except Exception as e:
        print(f"❌ Execution Error: {e}")


# ==========================================
# 3. 主入口逻辑
# ==========================================
def main():
    # 配置基础日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    parser = argparse.ArgumentParser(description="FullFact Project Entry Point")

    # 定义支持的命令
    parser.add_argument(
        'task',
        choices=['fetch_urls', 'spider', 'parse', 'download_images', 'process_image','normalize_labels', 'filter','extract_reasoning'],
        help="Choose a task to run:\n"
             "  fetch_urls:       Get all article links\n"
             "  spider:           Download article content\n"
             "  parse:            Convert raw JSON to JSONL (Basic)\n"
             "  filter:           Filter out records without images"
             "  download_images:  Download images from parsed dataset\n"
             "  process_image:          Repair and process images  (image_process.py)"
             "  normalize_labels: Convert raw JSON to JSONL AND add binary labels (Recommended)\n"
             "  extract_reasoning: Extract core reasoning using LLM\n"

    )

    args = parser.parse_args()

    # 任务分发
    if args.task == 'fetch_urls':
        run_fetch_urls()
    elif args.task == 'spider':
        run_spider()
    #得到fullfact_data_full.jsonl
    elif args.task == 'parse':
        run_parse()
    #得到parsed_full.jsonl
    elif args.task == 'filter':
        run_filter()
    #得到parsed_full_filterd.jsonl
    elif args.task == 'download_images':
        run_download_images()
    #得到fullfact_data_image.jsonl 和 下载图片
    elif args.task == 'process_image':
        run_process()
    #得到fullfact_data_image_processed.jsonl 和 修复图片
    elif args.task == 'normalize_labels':
        run_normalize_labels()
    #得到labeled_process_full.jsonl
    elif args.task == 'extract_reasoning':
        run_extract_reasoning()
    #得到 fullfact_with_reasoning_full.jsonl

    else:
        parser.print_help()


if __name__ == "__main__":
    main()