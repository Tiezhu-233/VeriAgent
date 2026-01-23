import requests
from bs4 import BeautifulSoup
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE = "https://fullfact.org"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; FullFactCrawler/1.0; +https://fullfact.org)"
}

def crawl_economy_urls():
    all_urls = []
    page = 1
    empty_pages = 0
    MAX_EMPTY = 3

    while True:
        url = f"{BASE}/economy/?page={page}"
        logging.info(f"Crawling: {url}")

        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            logging.warning(f"Stop: got status {resp.status_code}")
            break

        soup = BeautifulSoup(resp.text, "html.parser")

        # 最新结构
        links = soup.select("div.c-article-card a.c-article-card__link")

        # 旧结构
        if not links:
            links = soup.select("h2.article__title a")

        # 更早的 archive
        if not links:
            links = soup.select("ul.archive-list li a")

        # 最后保底（抓 /economy/xxx/ 的文章）
        if not links:
            links = soup.select('a[href^="/economy/"]:not([href="/economy/"])')

        # 处理文章链接
        page_urls = []
        for a in links:
            href = a.get("href")
            if href and href.startswith("/economy/") and href.count("/") > 2:
                full = BASE + href
                if full not in all_urls:
                    all_urls.append(full)
                    page_urls.append(full)

        logging.info(f"Page {page}: found {len(page_urls)} article links")

        # --------- 判断是否连续空页 ---------
        if len(page_urls) == 0:
            empty_pages += 1
            logging.info(f"Empty pages so far: {empty_pages}/{MAX_EMPTY}")

            if empty_pages >= MAX_EMPTY:
                logging.info("Reached 3 consecutive empty pages — stop crawling.")
                break
        else:
            empty_pages = 0  # 有内容则重置为空页计数
        # -------------------------------------

        page += 1
        time.sleep(1)

    # 保存结果
    with open("../../data/economy_urls.txt", "w", encoding="utf-8") as f:
        for u in all_urls:
            f.write(u + "\n")

    logging.info(f"Saved {len(all_urls)} economy URLs to economy_urls.txt")


if __name__ == "__main__":
    crawl_economy_urls()
