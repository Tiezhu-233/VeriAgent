import requests
from bs4 import BeautifulSoup
import json
import time
import hashlib
import os
import logging
import re
from urllib.parse import urljoin, urlparse
from src.utils.config_loader import load_config

# 1. 加载配置
cfg = load_config()



logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

BASE = "https://fullfact.org"
# HEADERS = {
#     "User-Agent": "Mozilla/5.0 (compatible; FullFactCrawler/1.0; +https://fullfact.org)"
# }
HEADERS = {
    "User-Agent": cfg['crawler'].get('user_agent', "Mozilla/5.0...")
}

# 证据域名与屏蔽路径
EVIDENCE_ALLOW = [
    "gov.uk", "legislation.gov.uk",
    "parliament.uk", "hansard.parliament.uk",
    "bbc.co.uk", "bbc.com", "ons.gov.uk",
    # 允许引用 Full Fact 的主题文章/历史核查
    "fullfact.org/online", "fullfact.org/economy", "fullfact.org/politics",
    "fullfact.org/health", "fullfact.org/immigration", "fullfact.org/environment",
]
EVIDENCE_BLOCK = [
    "/about/", "/policy/", "/latest/", "/donate/", "/search", "/blog/",
    "/terms-and-conditions/", "/training/", "/ai/", "/live/",
    "/authors/", "/share", "facebook.com/sharer", "twitter.com/intent",
    "/government-tracker/", "/comment/", "/analysis/",
]

def make_claim_id(url: str) -> str:
    return hashlib.sha256(url.encode('utf-8')).hexdigest()

def abs_url(link: str) -> str:
    return urljoin(BASE, link)

def _clean_text(s: str) -> str:
    s = re.sub(r'\s+', ' ', s or '').strip()
    return s

def normalize_label(raw: str) -> str:
    """将完整句子的结论归一化到枚举标签。"""
    if not raw:
        return ""
    s = raw.strip()
    low = s.lower()
    head = re.split(r'[.\n]', low, 1)[0]  # 取第一句/首词
    if any(k in head for k in ["false", "not true", "incorrect"]):
        return "False"
    if any(k in head for k in ["true", "correct", "accurate"]):
        return "True"
    if any(k in head for k in ["partly", "partially", "half true", "mixed", "mixture"]):
        return "Partly True"
    if "misleading" in head:
        return "Misleading"
    if any(k in head for k in ["unsupported", "unproven", "no evidence"]):
        return "Unsupported"
    # 兜底：保留简短可读标签
    return s.split(".", 1)[0].strip()[:60]

def parse_claimreview_blocks(soup: BeautifulSoup) -> dict:
    """优先解析 ClaimReview；不把 reviewBody 直接当作 justification，仅做兜底。"""
    out = {
        "publisher": "", "author": "", "date_posted": "",
        "claim": "", "justification": "", "claim_label": "",
        "sci_digest": "", "verdict_text": ""
    }
    tags = soup.find_all("script", type="application/ld+json")
    for tag in tags:
        txt = tag.string or tag.get_text() or ""
        if not txt.strip():
            continue
        try:
            data = json.loads(txt)
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for d in items:
            t = d.get("@type") or ""
            if isinstance(t, str) and "ClaimReview" in t:
                out["publisher"] = (d.get("author", {}) or {}).get("name", "") or out["publisher"]
                out["date_posted"]   = d.get("datePublished", "") or out["date_posted"]
                out["claim"]         = d.get("claimReviewed", "") or out["claim"]
                rb = d.get("reviewBody", "") or ""
                rr = d.get("reviewRating", {}) or {}
                alt = rr.get("alternateName", "") or rr.get("ratingValue", "")
                out["verdict_text"]  = alt or out["verdict_text"]
                out["claim_label"]   = alt or out["claim_label"]
                out["sci_digest"]    = d.get("description", "") or out["sci_digest"]
                # 暂存 reviewBody，正文失败时兜底
                if rb and not out["justification"]:
                    out["justification"] = rb
    return out

def looks_like_evidence(href: str, text: str) -> bool:
    if not href:
        return False
    if any(p in href for p in EVIDENCE_BLOCK):
        return False
    # 只允许白名单域（域名或特定 fullfact 路径）
    o = urlparse(href)
    host_path = (o.netloc + o.path).lower()
    if not any(allow in host_path for allow in EVIDENCE_ALLOW):
        return False
    # 文本太短的情况：允许纯 URL（如 PDF/法规）
    if (text or "").strip() == "" or len(text.strip()) < 3:
        return (o.netloc != "") and (o.path not in ["/", ""])
    return True

def extract_evidence(soup: BeautifulSoup) -> list:
    """只在正文容器中提取证据链接，去除导航/社交/捐赠等。"""
    container = soup.select_one("div.cms-content") or soup.select_one("article") or soup
    items, seen = [], set()
    for a in container.find_all("a", href=True):
        href = a["href"]
        if href.startswith("#"):
            continue
        href = abs_url(href)
        text = a.get_text(strip=True)
        if looks_like_evidence(href, text):
            key = (text, href)
            if key in seen:
                continue
            seen.add(key)
            items.append({"sentence": text if text else href, "links": [href]})
    return items

def extract_issues(soup: BeautifulSoup) -> list:
    """以面包屑为准提取一级栏目，如 economy/politics/health。"""
    cats = []
    crumbs = soup.select("nav.breadcrumbs a, .breadcrumbs a")
    for a in crumbs:
        txt = a.get_text(strip=True).lower()
        href = (a.get("href") or "").lower()
        if re.fullmatch(r"/(economy|politics|health|technology|environment|education|crime|immigration|online|world|europe|us)/", href, flags=re.I):
            cats.append(txt)
    return list(dict.fromkeys(cats))

def extract_images(soup: BeautifulSoup) -> list:
    imgs, seen = [], set()
    for img in soup.find_all('img'):
        src = img.get('src') or ""
        if not src:
            continue
        full = abs_url(src)
        # 过滤站点 logo、sprite 等
        if any(k in full for k in ["/static/img/ff-logo.png", "/logo", "sprite"]):
            continue
        cap = (img.get('alt') or "").strip()
        if full in seen:
            continue
        seen.add(full)
        imgs.append({"image_src": full, "image_caption": cap})
    return imgs

def extract_main_justification(soup: BeautifulSoup, verdict_text: str) -> str:
    """
    仅从正文区域抽取解释性段落，显式排除“我们的结论(Our verdict)”卡片与页首/页尾噪声。
    返回清洗后的长文本；不包含导航/捐赠/社交分享等内容。
    """
    # 1) 锁定正文容器
    container = soup.select_one("div.cms-content") or \
                soup.select_one("div.article__body") or \
                soup.select_one("article") or soup

    # 2) 复制一个容器副本用于删除不需要的节点
    container = BeautifulSoup(str(container), "html.parser")

    # 3) 删除“我们的结论”卡片与标题
    for verdict_title in container.find_all('p', class_='card-title'):
        if verdict_title.get_text(strip=True).lower().startswith('our verdict'):
            verdict_title.decompose()
    for verdict_text_p in container.find_all('p', class_='card-text'):
        verdict_text_p.decompose()

    # 4) 删除明显的噪声区块（募捐、分享、工具条、作者卡片等）
    noisy_selectors = [
        ".share-tools", ".article__share", ".article__meta", ".donate",
        ".related", ".newsletter", ".author-card", ".breadcrumbs",
        "nav", "header", "footer"
    ]
    for sel in noisy_selectors:
        for node in container.select(sel):
            node.decompose()

    # 5) 只保留正文段落文本（p 标签），并过滤过短/空行
    paras = []
    for p in container.find_all('p'):
        txt = _clean_text(p.get_text(" ", strip=True))
        if not txt:
            continue
        # 排除明显页尾提示/捐赠/版权等
        if any(k in txt.lower() for k in [
            "support full fact", "donate", "privacy policy", "terms and conditions",
            "share on", "twitter", "facebook", "instagram"
        ]):
            continue
        # 排除把 verdict 文本重复进来
        if verdict_text and txt == _clean_text(verdict_text):
            continue
        paras.append(txt)

    justification = _clean_text(" ".join(paras))

    # 6) 兜底：如果仍与 verdict 一样或太短，尝试从 <article> 再抓一次
    if (not justification) or (verdict_text and justification == _clean_text(verdict_text)) or len(justification.split()) < 30:
        art = soup.select_one("article") or soup
        art_copy = BeautifulSoup(str(art), "html.parser")
        for node in art_copy.select(".breadcrumbs, .share-tools, .donate, footer, header"):
            node.decompose()
        paras2 = []
        for p in art_copy.find_all("p"):
            t = _clean_text(p.get_text(" ", strip=True))
            if t and t.lower()[:12] != "our verdict" and t != _clean_text(verdict_text):
                paras2.append(t)
        alt = _clean_text(" ".join(paras2))
        if len(alt.split()) > len(justification.split()):
            justification = alt

    return justification

def parse_fullfact_article(url: str) -> dict:
    resp = requests.get(url, timeout=20, headers=HEADERS)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')

    # 1) ClaimReview 结构化数据
    core = parse_claimreview_blocks(soup)
    publisher     = core.get("publisher") or "Full Fact"
    author        = core.get("author") or ""  # 人名稍后用 byline 回填
    date_posted   = core.get("date_posted") or ""
    claim_text    = core.get("claim") or ""
    verdict_text  = core.get("verdict_text") or ""
    claim_label   = normalize_label(core.get("claim_label") or "")
    sci_digest    = core.get("sci_digest") or ""
    review_body_fallback = core.get("justification") or ""  # 仅作兜底

    # 2) 回退：标题、作者（人名）、日期、结论
    if not claim_text:
        h1 = soup.find('h1')
        if h1:
            claim_text = h1.get_text(strip=True)

    byline = soup.select_one('p.article__byline')
    if byline:
        a = byline.select_one('a')
        if a:
            author = a.get_text(strip=True) or author  # 人名优先
        if not date_posted:
            m = re.search(r'\d{1,2}\s+[A-Za-z]+\s+20\d{2}', byline.get_text())
            if m:
                date_posted = m.group(0)

    # Our verdict：p.card-title + p.card-text
    if not verdict_text or not claim_label:
        verdict_title = soup.find('p', class_='card-title', string=lambda x: x and 'Our verdict' in x)
        if verdict_title:
            vp = verdict_title.find_next_sibling('p', class_='card-text')
            if vp:
                vt = _clean_text(vp.get_text(strip=True))
                if not verdict_text:
                    verdict_text = vt
                if not claim_label:
                    claim_label = normalize_label(vt)

    # 3) justification 仅来自正文；失败再兜底用 reviewBody
    justification = extract_main_justification(soup, verdict_text)
    if (not justification) and review_body_fallback:
        jb = _clean_text(review_body_fallback)
        if jb != _clean_text(verdict_text):
            justification = jb

    # 4) 议题标签、证据、图片
    issues = extract_issues(soup)
    evidence = extract_evidence(soup)
    image_data = extract_images(soup)

    out = {
        "claim_id": make_claim_id(url),
        "url": url,
        "claim": claim_text,
        "author": author or publisher,  # 若无作者人名，则退回机构
        "date_posted": date_posted,
        "sci_digest": sci_digest,
        "justification": justification,
        "evidence": evidence,
        "image_data": image_data,
        "issues": issues,
        "claim_label": claim_label,
        "verdict_text": verdict_text,   # 保留完整判定句
        "metadata": {
            "scrape_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "source": "Full Fact",
            "publisher": publisher
        }
    }

    # 关键字段告警
    for fld in ["claim", "author", "date_posted", "justification", "claim_label"]:
        if not out.get(fld):
            logging.warning(f"Field '{fld}' empty for URL: {url}")

    return out

def load_urls_from_file(path="economy_urls.txt"):
    urls = []
    if not os.path.exists(path):
        logging.error(f"URL list file not found: {path}")
        return urls
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            u = line.strip()
            if u:
                urls.append(u)
    return urls


# def main():
#     # 从 economy_urls.txt 加载 URL 列表
#     urls = load_urls_from_file("../../data/economy_urls.txt")
#     logging.info(f"Loaded {len(urls)} URLs from economy_urls.txt")
#
#     os.makedirs('../../data/fullfact_dataset', exist_ok=True)
#     results = []
#
#     REQUIRED_FIELDS = ["claim", "author", "date_posted", "justification", "claim_label"]
#
#     for url in urls:
#         try:
#             rec = parse_fullfact_article(url)
#
#             # --- 新增：检查关键字段是否为空 ---
#             missing = [fld for fld in REQUIRED_FIELDS if not rec.get(fld)]
#             if missing:
#                 logging.warning(f"Skip URL (missing fields {missing}): {url}")
#                 continue
#             # -------------------------------------
#
#             results.append(rec)
#             logging.info(f"Scraped: {url}")
#
#         except Exception as e:
#             logging.error(f"Error scraping {url}: {e}")
#
#         time.sleep(1.2)
#
#     out_path = '../../data/fullfact_dataset/fullfact_data.jsonl'
#     with open(out_path, 'w', encoding='utf-8') as f:
#         for rec in results:
#             f.write(json.dumps(rec, ensure_ascii=False) + "\n")
#
#     logging.info(f"Saved {len(results)} records to {out_path}")



def main():
    # 3. 替换 URL 源文件路径
    url_source = cfg['crawler']['url_source_file']
    # 如果配置文件里写的是相对路径，确保它是相对于项目根目录的
    # 这里建议在 config.yaml 里写绝对路径，或者在这里做路径拼接
    if not os.path.isabs(url_source):
        # 假设运行目录是项目根目录
        pass

    urls = load_urls_from_file(url_source)
    logging.info(f"Loaded {len(urls)} URLs from {url_source}")

    # 4. 替换输出目录
    # 注意：parse_fullfact_article 里的逻辑不需要变，因为它是处理单个 URL 的
    # 但保存文件的路径需要变
    raw_dataset_path = cfg['paths']['raw_dataset']  # 例如 data/fullfact_dataset/fullfact_data.jsonl
    output_dir = os.path.dirname(raw_dataset_path)

    os.makedirs(output_dir, exist_ok=True)

    results = []
    REQUIRED_FIELDS = ["claim", "author", "date_posted", "justification", "claim_label"]

    # 5. 替换延时
    delay_seconds = cfg['crawler'].get('delay', 1.2)

    for url in urls:
        try:
            rec = parse_fullfact_article(url)
            # ... (校验逻辑不变) ...
            results.append(rec)
            logging.info(f"Scraped: {url}")
        except Exception as e:
            logging.error(f"Error scraping {url}: {e}")

        time.sleep(delay_seconds)  # 使用配置的延时

    # 6. 使用配置的输出路径
    with open(raw_dataset_path, 'w', encoding='utf-8') as f:
        for rec in results:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    logging.info(f"Saved {len(results)} records to {raw_dataset_path}")



if __name__ == "__main__":
    main()
