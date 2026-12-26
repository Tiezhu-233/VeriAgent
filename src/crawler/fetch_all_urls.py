import logging
import os
import time

import requests
from bs4 import BeautifulSoup

from src.utils.config_loader import load_config

# 配置日志
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

BASE = "https://fullfact.org"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; FullFactCrawler/1.0; +https://fullfact.org)"}

# 定义你想爬取的所有分支
CATEGORIES = [
    "economy",
    "health",
    "crime",
    "education",
    "immigration",
    "law",
    "europe",
    "environment",
]


def crawl_category_urls(category):
    """爬取单个分类下的所有文章链接"""
    category_urls = []
    page = 1
    empty_pages = 0
    MAX_EMPTY = 3

    while True:
        url = f"{BASE}/{category}/?page={page}"
        logging.info(f"Checking [{category}]: {url}")

        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                logging.warning(f"Stop {category}: got status {resp.status_code}")
                break

            soup = BeautifulSoup(resp.text, "html.parser")

            # 兼容多种页面结构的提取逻辑 (沿用你原有的逻辑)
            links = soup.select("div.c-article-card a.c-article-card__link")
            if not links:
                links = soup.select("h2.article__title a")
            if not links:
                links = soup.select("ul.archive-list li a")
            if not links:
                links = soup.select(f'a[href^="/{category}/"]:not([href="/{category}/"])')

            page_urls = []
            for a in links:
                href = a.get("href")
                # 确保链接属于当前分类且不是只有分类名的短链
                if href and href.startswith(f"/{category}/") and href.count("/") > 2:
                    full = BASE + href
                    if full not in category_urls:
                        page_urls.append(full)

            # 去重加入
            new_links = [u for u in page_urls if u not in category_urls]
            category_urls.extend(new_links)

            logging.info(f"  Found {len(new_links)} new links on page {page}")

            # 连续空页检查
            if not new_links:
                empty_pages += 1
                if empty_pages >= MAX_EMPTY:
                    logging.info(f"  Reached limit of empty pages for {category}. Moving next.")
                    break
            else:
                empty_pages = 0

            page += 1
            time.sleep(1)  # 礼貌爬取

        except Exception as e:
            logging.error(f"Error crawling {url}: {e}")
            break

    return category_urls


def main():
    all_unique_urls = set()

    # 遍历所有分类
    for cat in CATEGORIES:
        logging.info(f"=== Starting Category: {cat} ===")
        urls = crawl_category_urls(cat)
        all_unique_urls.update(urls)
        logging.info(f"=== Finished {cat}, Total accumulated: {len(all_unique_urls)} ===")

    # 确保输出目录存在 (相对于运行脚本的根目录)
    output_file = load_config()["crawler"]["url_source_file"]
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as f:
        for u in sorted(list(all_unique_urls)):
            f.write(u + "\n")

    logging.info(f"Saved {len(all_unique_urls)} TOTAL unique URLs to {output_file}")


if __name__ == "__main__":
    main()
