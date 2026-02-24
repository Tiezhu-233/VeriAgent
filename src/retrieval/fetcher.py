"""
Content Fetcher - 网页内容抓取与提取
"""
import asyncio
import aiohttp
import requests
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import re
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

logger = logging.getLogger(__name__)


@dataclass
class FetchedContent:
    """抓取的网页内容数据类"""
    url: str
    title: str
    text: str
    meta_description: str = ""
    domain: str = ""
    success: bool = True
    error: str = ""
    paragraphs: List[str] = field(default_factory=list)
    word_count: int = 0


class ContentFetcher:
    """网页内容抓取器"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Args:
            config: 抓取配置
                {
                    "timeout": 30,
                    "max_workers": 5,
                    "user_agent": "...",
                    "max_content_length": 50000,  # 最大内容长度
                    "min_paragraph_length": 50,   # 最小段落长度
                }
        """
        self.config = config or {}
        self.timeout = self.config.get("timeout", 30)
        self.max_workers = self.config.get("max_workers", 5)
        self.user_agent = self.config.get(
            "user_agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        )
        self.max_content_length = self.config.get("max_content_length", 50000)
        self.min_paragraph_length = self.config.get("min_paragraph_length", 50)
        
        self.headers = {
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }
    
    def fetch_url(self, url: str) -> FetchedContent:
        """
        抓取单个URL内容
        
        Args:
            url: 目标URL
            
        Returns:
            FetchedContent对象
        """
        try:
            response = requests.get(
                url, 
                headers=self.headers, 
                timeout=self.timeout,
                allow_redirects=True
            )
            response.raise_for_status()
            
            # 检查内容类型
            content_type = response.headers.get("Content-Type", "")
            if "text/html" not in content_type.lower():
                return FetchedContent(
                    url=url,
                    title="",
                    text="",
                    success=False,
                    error=f"Non-HTML content: {content_type}"
                )
            
            # 解析HTML
            return self._parse_html(url, response.text)
            
        except requests.Timeout:
            return FetchedContent(url=url, title="", text="", success=False, error="Timeout")
        except requests.RequestException as e:
            return FetchedContent(url=url, title="", text="", success=False, error=str(e))
        except Exception as e:
            return FetchedContent(url=url, title="", text="", success=False, error=str(e))
    
    def _parse_html(self, url: str, html: str) -> FetchedContent:
        """解析HTML内容"""
        soup = BeautifulSoup(html, "html.parser")
        
        # 移除script和style标签
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()
        
        # 提取标题
        title = ""
        if soup.title:
            title = soup.title.string or ""
        
        # 提取meta description
        meta_desc = ""
        meta_tag = soup.find("meta", attrs={"name": "description"})
        if meta_tag:
            meta_desc = meta_tag.get("content", "")
        
        # 提取正文
        # 优先从article或main标签提取
        main_content = soup.find("article") or soup.find("main") or soup.find("body")
        
        paragraphs = []
        if main_content:
            for p in main_content.find_all(["p", "li", "td"]):
                text = p.get_text(strip=True)
                if len(text) >= self.min_paragraph_length:
                    paragraphs.append(text)
        
        # 合并文本
        full_text = "\n\n".join(paragraphs)
        
        # 截断过长内容
        if len(full_text) > self.max_content_length:
            full_text = full_text[:self.max_content_length] + "..."
        
        # 提取域名
        domain = urlparse(url).netloc
        
        return FetchedContent(
            url=url,
            title=title.strip(),
            text=full_text,
            meta_description=meta_desc,
            domain=domain,
            paragraphs=paragraphs,
            word_count=len(full_text.split()),
            success=True
        )
    
    def fetch_urls(self, urls: List[str]) -> List[FetchedContent]:
        """
        并行抓取多个URL
        
        Args:
            urls: URL列表
            
        Returns:
            FetchedContent列表
        """
        results = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            future_to_url = {executor.submit(self.fetch_url, url): url for url in urls}
            
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    logger.error(f"Failed to fetch {url}: {e}")
                    results.append(FetchedContent(
                        url=url, title="", text="", success=False, error=str(e)
                    ))
        
        return results
    
    async def fetch_url_async(self, session: aiohttp.ClientSession, url: str) -> FetchedContent:
        """异步抓取单个URL"""
        try:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=self.timeout)) as response:
                if response.status != 200:
                    return FetchedContent(
                        url=url, title="", text="", 
                        success=False, error=f"HTTP {response.status}"
                    )
                
                html = await response.text()
                return self._parse_html(url, html)
                
        except asyncio.TimeoutError:
            return FetchedContent(url=url, title="", text="", success=False, error="Timeout")
        except Exception as e:
            return FetchedContent(url=url, title="", text="", success=False, error=str(e))
    
    async def fetch_urls_async(self, urls: List[str]) -> List[FetchedContent]:
        """异步并行抓取多个URL"""
        connector = aiohttp.TCPConnector(limit=self.max_workers)
        async with aiohttp.ClientSession(headers=self.headers, connector=connector) as session:
            tasks = [self.fetch_url_async(session, url) for url in urls]
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 处理异常
            processed = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    processed.append(FetchedContent(
                        url=urls[i], title="", text="", 
                        success=False, error=str(result)
                    ))
                else:
                    processed.append(result)
            
            return processed


class ContentCleaner:
    """内容清洗工具"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        """清洗文本"""
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', text)
        return text.strip()
    
    @staticmethod
    def extract_key_sentences(text: str, keywords: List[str], max_sentences: int = 5) -> List[str]:
        """
        提取包含关键词的关键句子
        
        Args:
            text: 原文本
            keywords: 关键词列表
            max_sentences: 最大句子数
            
        Returns:
            关键句子列表
        """
        # 分句
        sentences = re.split(r'[.!?]\s+', text)
        
        # 根据关键词匹配度排序
        scored_sentences = []
        keywords_lower = [k.lower() for k in keywords]
        
        for sent in sentences:
            if len(sent.strip()) < 20:
                continue
            sent_lower = sent.lower()
            score = sum(1 for kw in keywords_lower if kw in sent_lower)
            if score > 0:
                scored_sentences.append((sent.strip(), score))
        
        # 按分数排序
        scored_sentences.sort(key=lambda x: x[1], reverse=True)
        
        return [s[0] for s in scored_sentences[:max_sentences]]
