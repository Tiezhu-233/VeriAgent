import os
import json
import requests
import base64
import time
import shutil
from io import BytesIO
from PIL import Image
from src.utils.config_loader import load_config

# 初始化日志配置
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def get_extension(content_type, url):
    """根据 Content-Type 或 URL 推断扩展名"""
    if "jpeg" in content_type or "jpg" in content_type:
        return ".jpg"
    if "png" in content_type:
        return ".png"
    if "gif" in content_type:
        return ".gif"

    # 从 URL 猜测
    lower_url = url.lower()
    if lower_url.endswith(".jpg") or lower_url.endswith(".jpeg"):
        return ".jpg"
    if lower_url.endswith(".png"):
        return ".png"

    # 默认
    return ".jpg"


def download_image(url, save_path, headers):
    """下载图片并保存"""
    try:
        # 处理 Base64 图片
        if url.startswith("data:image"):
            # 简单的 Base64 处理，更复杂的处理已在 process_fullfact_dataset.py 中实现
            # 这里我们尝试直接保存，或者解码
            try:
                head, context = url.split(",", 1)
                img_data = base64.b64decode(context)
                with open(save_path, 'wb') as f:
                    f.write(img_data)
                return True
            except Exception as e:
                logging.error(f"Base64 decode error: {e}")
                return False

        # 处理网络图片
        response = requests.get(url, headers=headers, timeout=15)
        if response.status_code == 200:
            # 尝试用 PIL 打开验证一下是否为有效图片
            image = Image.open(BytesIO(response.content))
            # 统一转换为 RGB 防止 PNG 透明通道在某些后续处理中报错（可选）
            if image.mode in ("RGBA", "P"):
                image = image.convert("RGB")

            image.save(save_path)
            return True
        else:
            logging.warning(f"Failed to download {url}: Status {response.status_code}")
            return False
    except Exception as e:
        logging.error(f"Error downloading {url}: {e}")
        return False


def main():
    # 1. 加载配置
    try:
        cfg = load_config()
    except Exception as e:
        logging.error(f"Configuration load failed: {e}")
        return

    # 2. 获取路径配置
    input_file = cfg['paths']['processed_dataset']  # ./data/fullfact_dataset/parsed_full.jsonl
    image_dir = cfg['paths']['image_dir']  # ./data/blurred_images_full

    # 爬虫配置
    user_agent = cfg['crawler'].get('user_agent', "Mozilla/5.0")
    headers = {"User-Agent": user_agent}

    # 确保输出目录存在
    ensure_dir(image_dir)
    logging.info(f"Images will be saved to: {image_dir}")
    logging.info(f"Reading data from: {input_file}")

    if not os.path.exists(input_file):
        logging.error(f"Input file not found: {input_file}")
        return

    success_count = 0
    fail_count = 0
    skipped_count = 0

    # 3. 读取 JSONL 并处理
    with open(input_file, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f):
            line = line.strip()
            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                logging.warning(f"Line {line_num + 1}: Invalid JSON, skipping.")
                continue

            # 过滤：检查是否有 image_data
            image_data_list = item.get('image_data', [])
            if not image_data_list:
                skipped_count += 1
                continue

            claim_id = item.get('claim_id', f"unknown_{line_num}")

            # 遍历该记录下的所有图片
            for idx, img_info in enumerate(image_data_list):
                src = img_info.get('image_src')
                if not src:
                    continue

                # 构建文件名: raw_{claim_id}_{index}.png
                # 注意：process_fullfact_dataset.py 里的 repair 逻辑期望文件名包含 raw_ 和 .png
                filename = f"raw_{claim_id}_{idx}.png"
                save_path = os.path.join(image_dir, filename)

                # 如果文件已存在，跳过（断点续传）
                if os.path.exists(save_path):
                    # logging.info(f"File exists, skipping: {filename}")
                    success_count += 1
                    continue

                logging.info(f"Downloading ({line_num}): {filename} <- {src[:60]}...")

                if download_image(src, save_path, headers):
                    success_count += 1
                else:
                    fail_count += 1

                # 稍微延时，避免请求过快
                time.sleep(0.5)

    logging.info("=" * 30)
    logging.info("Download Finished")
    logging.info(f"Total entries processed: {line_num + 1}")
    logging.info(f"Entries without images (skipped): {skipped_count}")
    logging.info(f"Images downloaded/existed: {success_count}")
    logging.info(f"Images failed: {fail_count}")
    logging.info("=" * 30)


if __name__ == "__main__":
    main()