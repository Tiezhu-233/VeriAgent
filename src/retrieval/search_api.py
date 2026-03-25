"""
Search API Client - 支持多种搜索引擎API
支持: Google Custom Search, Bing Web Search, SerpAPI, DuckDuckGo (免费), Mock (调试用)
"""
import os
import json
import time
import hashlib
import re
import random
import requests
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果数据类"""
    title: str
    url: str
    snippet: str
    source: str  # 来源搜索引擎
    rank: int    # 原始排名


class BaseSearchClient(ABC):
    """搜索客户端基类"""
    
    @abstractmethod
    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        pass


def _resolve_env(value: Any) -> Any:
    """
    Resolve ${ENV_VAR} style placeholders from config files.
    Leaves non-string values unchanged.
    """
    if not isinstance(value, str):
        return value
    m = re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value.strip())
    if not m:
        return value
    env_name = m.group(1)
    return os.getenv(env_name, "")


class GoogleSearchClient(BaseSearchClient):
    """Google Custom Search API 客户端"""
    
    def __init__(self, api_key: str, cx: str):
        """
        Args:
            api_key: Google API Key
            cx: Custom Search Engine ID
        """
        self.api_key = api_key
        self.cx = cx
        self.base_url = "https://www.googleapis.com/customsearch/v1"
    
    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        results = []
        # Google API 每次最多返回10条
        for start in range(1, num_results + 1, 10):
            params = {
                "key": self.api_key,
                "cx": self.cx,
                "q": query,
                "start": start,
                "num": min(10, num_results - start + 1)
            }
            try:
                response = requests.get(self.base_url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()
                
                for i, item in enumerate(data.get("items", [])):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("link", ""),
                        snippet=item.get("snippet", ""),
                        source="google",
                        rank=start + i
                    ))
            except Exception as e:
                logger.error(f"Google search error: {e}")
                break
        
        return results[:num_results]


class BingSearchClient(BaseSearchClient):
    """Bing Web Search API 客户端"""
    
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.bing.microsoft.com/v7.0/search"
    
    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        headers = {"Ocp-Apim-Subscription-Key": self.api_key}
        params = {"q": query, "count": num_results, "mkt": "en-GB"}
        
        results = []
        try:
            response = requests.get(
                self.base_url, 
                headers=headers, 
                params=params, 
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            for i, item in enumerate(data.get("webPages", {}).get("value", [])):
                results.append(SearchResult(
                    title=item.get("name", ""),
                    url=item.get("url", ""),
                    snippet=item.get("snippet", ""),
                    source="bing",
                    rank=i + 1
                ))
        except Exception as e:
            logger.error(f"Bing search error: {e}")
        
        return results


class SerpAPIClient(BaseSearchClient):
    """SerpAPI 客户端 (支持多搜索引擎的统一API)"""
    
    def __init__(self, api_key: str, engine: str = "google"):
        self.api_key = api_key
        self.engine = engine
        self.base_url = "https://serpapi.com/search"
    
    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        params = {
            "api_key": self.api_key,
            "engine": self.engine,
            "q": query,
            "num": num_results
        }
        
        results = []
        try:
            response = requests.get(self.base_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            
            for i, item in enumerate(data.get("organic_results", [])):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("link", ""),
                    snippet=item.get("snippet", ""),
                    source=f"serpapi_{self.engine}",
                    rank=i + 1
                ))
        except Exception as e:
            logger.error(f"SerpAPI search error: {e}")
        
        return results


class TavilySearchClient(BaseSearchClient):
    """Tavily Search API client with retry/backoff for rate limits."""

    def __init__(
        self,
        api_key: str,
        search_depth: str = "advanced",
        topic: str = "general",
        include_answer: bool = False,
        include_raw_content: bool = False,
        max_retries: int = 4,
        base_backoff: float = 1.5,
        timeout: int = 30,
    ):
        self.api_key = api_key
        self.search_depth = search_depth
        self.topic = topic
        self.include_answer = include_answer
        self.include_raw_content = include_raw_content
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.timeout = timeout
        self.base_url = "https://api.tavily.com/search"

    def _sleep_backoff(self, attempt: int) -> None:
        # Exponential backoff with jitter to reduce synchronized retries.
        jitter = random.uniform(0.0, 0.5)
        sleep_s = self.base_backoff * (2 ** (attempt - 1)) + jitter
        time.sleep(sleep_s)

    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        if not self.api_key:
            logger.error("Tavily search skipped: missing API key")
            return []

        payload: Dict[str, Any] = {
            "api_key": self.api_key,
            "query": query,
            "search_depth": self.search_depth,
            "topic": self.topic,
            "include_answer": self.include_answer,
            "include_raw_content": self.include_raw_content,
            "max_results": num_results,
        }
        headers = {"Content-Type": "application/json"}
        retriable_codes = {403, 429, 500, 502, 503, 504}

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = requests.post(
                    self.base_url,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout,
                )

                if resp.status_code in retriable_codes:
                    logger.warning(
                        "Tavily HTTP %d (attempt %d/%d): query=%r",
                        resp.status_code,
                        attempt,
                        self.max_retries,
                        query[:80],
                    )
                    if attempt < self.max_retries:
                        self._sleep_backoff(attempt)
                        continue

                resp.raise_for_status()
                data = resp.json()

                items = data.get("results", []) or []
                results: List[SearchResult] = []
                for i, item in enumerate(items[:num_results]):
                    snippet = item.get("content", "") or item.get("raw_content", "") or ""
                    results.append(
                        SearchResult(
                            title=item.get("title", ""),
                            url=item.get("url", ""),
                            snippet=snippet,
                            source="tavily",
                            rank=i + 1,
                        )
                    )

                return results

            except requests.HTTPError as e:
                status = e.response.status_code if e.response is not None else None
                logger.error(
                    "Tavily HTTP error status=%s attempt=%d/%d: %s",
                    status,
                    attempt,
                    self.max_retries,
                    e,
                )
                if status in retriable_codes and attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    continue
                return []
            except requests.RequestException as e:
                logger.warning(
                    "Tavily request error attempt=%d/%d: %s",
                    attempt,
                    self.max_retries,
                    e,
                )
                if attempt < self.max_retries:
                    self._sleep_backoff(attempt)
                    continue
                return []
            except Exception as e:
                logger.error("Tavily search parse error: %s", e)
                return []

        return []


class DuckDuckGoClient(BaseSearchClient):
    """DuckDuckGo search client (free, no API key required).

    Default provider is `ddgs` (pip install ddgs).
    Falls back to legacy `duckduckgo_search`, then HTML scraping as a last resort.
    """

    def __init__(self):
        self._provider = None
        self._ddgs_class = None
        self._max_retries = 3
        self._base_backoff = 1.0
        try:
            from ddgs import DDGS as DDGSNew
            self._ddgs_class = DDGSNew
            self._provider = "ddgs"
            logger.info("DuckDuckGo: using ddgs library")
        except ImportError:
            try:
                from duckduckgo_search import DDGS as DDGSLegacy
                self._ddgs_class = DDGSLegacy
                self._provider = "duckduckgo_search"
                logger.info("DuckDuckGo: using legacy duckduckgo_search library")
            except ImportError:
                logger.info("DuckDuckGo: no client library installed, using HTML fallback")

    def _rewrite_query_for_retry(self, query: str) -> Optional[str]:
        """
        Build one retry query when the original query returns empty.
        Keep intent while reducing brittle syntax.
        """
        q = (query or "").strip()
        if not q:
            return None

        # 1) Drop site: filters for retry to avoid over-constraining.
        q_no_site = re.sub(r"\bsite:[^\s|]+", " ", q, flags=re.IGNORECASE)
        q_no_site = re.sub(r"\s+", " ", q_no_site).strip()
        if q_no_site and q_no_site.lower() != q.lower():
            return q_no_site

        # 2) If it's a long question, compress to meaningful tokens.
        tokens = re.findall(r"[A-Za-z0-9%]+", q.lower())
        compact = " ".join(tokens[:10]).strip()
        if compact and compact != q.lower():
            return compact

        return None

    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        retry_query = self._rewrite_query_for_retry(query)
        query_plan = [query]
        if retry_query and retry_query not in query_plan:
            query_plan.append(retry_query)

        # Primary path: ddgs / legacy library with retries + backoff
        if self._ddgs_class is not None:
            for i, q in enumerate(query_plan):
                results = self._search_via_lib(
                    q,
                    num_results,
                    max_retries=self._max_retries,
                    base_backoff=self._base_backoff,
                )
                if results:
                    if i > 0:
                        logger.info("DuckDuckGo: recovered with rewritten query=%r", q[:80])
                    return results
                logger.warning("DuckDuckGo: empty results for query attempt %d: %r", i + 1, q[:80])

        # Last resort: HTML fallback (can be blocked by network/proxy)
        for i, q in enumerate(query_plan):
            results = self._search_via_html(q, num_results)
            if results:
                if i > 0:
                    logger.info("DuckDuckGo HTML: recovered with rewritten query=%r", q[:80])
                return results

        return []

    def _search_via_lib(
        self,
        query: str,
        num_results: int,
        max_retries: int = 3,
        base_backoff: float = 1.0,
    ) -> List[SearchResult]:
        """Search using ddgs/duckduckgo_search library."""
        DDGS = self._ddgs_class
        for attempt in range(1, max_retries + 1):
            try:
                results: List[SearchResult] = []
                # Try context manager first (older API), then direct call.
                try:
                    ddgs = DDGS()
                    ddgs_ctx = ddgs.__enter__()
                    hits = list(ddgs_ctx.text(query, max_results=num_results))
                    ddgs.__exit__(None, None, None)
                except (AttributeError, TypeError):
                    logger.info("DDGS context manager not supported, using direct instantiation")
                    ddgs = DDGS()
                    hits = list(ddgs.text(query, max_results=num_results))

                logger.info(
                    "DuckDuckGo(%s): query=%r attempt=%d/%d returned %d raw hits",
                    self._provider,
                    query[:60],
                    attempt,
                    max_retries,
                    len(hits),
                )
                for i, item in enumerate(hits):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("href", item.get("link", "")),
                        snippet=item.get("body", item.get("snippet", "")),
                        source="duckduckgo",
                        rank=i + 1,
                    ))

                if results:
                    return results

            except Exception as e:
                logger.warning(
                    "DuckDuckGo library search error attempt=%d/%d: %s: %s",
                    attempt,
                    max_retries,
                    type(e).__name__,
                    e,
                )

            if attempt < max_retries:
                sleep_s = base_backoff * (2 ** (attempt - 1))
                time.sleep(sleep_s)

        return []

    def _search_via_html(self, query: str, num_results: int) -> List[SearchResult]:
        """Fallback: manually scrape DuckDuckGo HTML page."""
        import re as _re
        results = []
        try:
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (X11; Linux x86_64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                )
            }
            resp = requests.post(
                "https://html.duckduckgo.com/html/",
                data={"q": query, "b": ""},
                headers=headers,
                timeout=15,
            )
            resp.raise_for_status()
            html = resp.text

            link_pattern = _re.compile(
                r'<a\s+rel="nofollow"\s+class="result__a"\s+href="([^"]+)"[^>]*>'
                r'(.*?)</a>',
                _re.DOTALL,
            )
            snippet_pattern = _re.compile(
                r'<a\s+class="result__snippet"[^>]*>(.*?)</a>',
                _re.DOTALL,
            )

            links = link_pattern.findall(html)
            snippets = snippet_pattern.findall(html)

            for i, (url, title) in enumerate(links[:num_results]):
                clean_title = _re.sub(r'<[^>]+>', '', title).strip()
                clean_snippet = ""
                if i < len(snippets):
                    clean_snippet = _re.sub(r'<[^>]+>', '', snippets[i]).strip()
                if url and clean_title:
                    results.append(SearchResult(
                        title=clean_title,
                        url=url,
                        snippet=clean_snippet,
                        source="duckduckgo",
                        rank=i + 1,
                    ))
        except Exception as e:
            logger.error(f"DuckDuckGo HTML search error: {e}")
        return results[:num_results]

class MockSearchClient(BaseSearchClient):
    """
    Mock 搜索客户端 (用于调试, 不消耗任何API配额)

    工作模式:
    1. 如果存在缓存文件, 从中读取之前真实搜索过的结果
    2. 否则返回预设的模拟搜索结果
    """

    def __init__(self, cache_dir: str = "./data/search_cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

    def _cache_path(self, query: str) -> str:
        key = hashlib.md5(query.encode()).hexdigest()
        return os.path.join(self.cache_dir, f"{key}.json")

    def search(self, query: str, num_results: int = 10) -> List[SearchResult]:
        # Try to load from cache first
        cache_file = self._cache_path(query)
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                logger.info(f"Mock: loaded {len(cached)} cached results for: {query}")
                return [
                    SearchResult(
                        title=r["title"],
                        url=r["url"],
                        snippet=r["snippet"],
                        source="mock_cached",
                        rank=r.get("rank", i + 1),
                    )
                    for i, r in enumerate(cached[:num_results])
                ]
            except Exception as e:
                logger.warning(f"Mock cache read error: {e}")

        # Return generic mock results
        logger.info(f"Mock: returning synthetic results for: {query}")
        return [
            SearchResult(
                title=f"Mock result {i+1} for: {query}",
                url=f"https://example.com/mock/{i+1}",
                snippet=f"This is a mock search result for the query '{query}'. "
                        f"No real API was called.",
                source="mock",
                rank=i + 1,
            )
            for i in range(min(num_results, 3))
        ]

    @staticmethod
    def save_to_cache(
        cache_dir: str,
        query: str,
        results: List[SearchResult],
    ):
        """Save real search results to cache for later mock use."""
        os.makedirs(cache_dir, exist_ok=True)
        key = hashlib.md5(query.encode()).hexdigest()
        path = os.path.join(cache_dir, f"{key}.json")
        data = [
            {
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "source": r.source,
                "rank": r.rank,
            }
            for r in results
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)


class SearchClient:
    """统一搜索客户端 - 支持多引擎查询和结果合并"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: 搜索配置
                {
                    "engines": ["google", "bing"],  # 使用的搜索引擎
                    "google": {"api_key": "...", "cx": "..."},
                    "bing": {"api_key": "..."},
                    "serpapi": {"api_key": "...", "engine": "google"},
                    "delay": 1.0,  # 请求间隔
                    "results_per_engine": 10
                }
        """
        self.config = config
        self.clients = {}
        self.delay = config.get("delay", 1.0)
        self.results_per_engine = config.get("results_per_engine", 10)
        
        self._init_clients()
    
    def _init_clients(self):
        """初始化搜索客户端"""
        engines = self.config.get("engines", [])
        
        if "google" in engines and "google" in self.config:
            google_cfg = self.config["google"]
            self.clients["google"] = GoogleSearchClient(
                api_key=_resolve_env(google_cfg.get("api_key", "")),
                cx=_resolve_env(google_cfg.get("cx", "")),
            )
        
        if "bing" in engines and "bing" in self.config:
            bing_cfg = self.config["bing"]
            self.clients["bing"] = BingSearchClient(
                api_key=_resolve_env(bing_cfg.get("api_key", "")),
            )
        
        if "serpapi" in engines and "serpapi" in self.config:
            serp_cfg = self.config["serpapi"]
            self.clients["serpapi"] = SerpAPIClient(
                api_key=_resolve_env(serp_cfg.get("api_key", "")),
                engine=serp_cfg.get("engine", "google")
            )

        if "tavily" in engines and "tavily" in self.config:
            tavily_cfg = self.config["tavily"]
            tavily_key = _resolve_env(tavily_cfg.get("api_key", ""))
            if tavily_key:
                self.clients["tavily"] = TavilySearchClient(
                    api_key=tavily_key,
                    search_depth=tavily_cfg.get("search_depth", "advanced"),
                    topic=tavily_cfg.get("topic", "general"),
                    include_answer=bool(tavily_cfg.get("include_answer", False)),
                    include_raw_content=bool(tavily_cfg.get("include_raw_content", False)),
                    max_retries=int(tavily_cfg.get("max_retries", 4)),
                    base_backoff=float(tavily_cfg.get("base_backoff", 1.5)),
                    timeout=int(tavily_cfg.get("timeout", 30)),
                )
            else:
                logger.warning(
                    "Engine 'tavily' enabled but api_key is empty. "
                    "Set search.tavily.api_key or TAVILY_API_KEY."
                )

        if "duckduckgo" in engines:
            self.clients["duckduckgo"] = DuckDuckGoClient()

        if "mock" in engines:
            cache_dir = self.config.get("mock", {}).get(
                "cache_dir", "./data/search_cache"
            )
            self.clients["mock"] = MockSearchClient(cache_dir=cache_dir)

        active = list(self.clients.keys())
        missing = [e for e in engines if e not in self.clients]
        logger.info("SearchClient engines requested=%s active=%s", engines, active)
        if missing:
            logger.warning("SearchClient engines not activated=%s", missing)
    
    def search(
        self, 
        query: str, 
        num_results: int = 10,
        engines: Optional[List[str]] = None
    ) -> List[SearchResult]:
        """
        执行搜索查询
        
        Args:
            query: 搜索查询
            num_results: 每个引擎返回的结果数
            engines: 指定使用的搜索引擎,None则使用全部
            
        Returns:
            搜索结果列表
        """
        all_results = []
        use_engines = engines or list(self.clients.keys())
        logger.info("SearchClient.search use_engines=%s query=%r", use_engines, query[:80])
        
        for engine in use_engines:
            if engine not in self.clients:
                logger.warning(f"Engine {engine} not configured")
                continue
            
            try:
                results = self.clients[engine].search(query, num_results)
                all_results.extend(results)
                logger.info(f"Got {len(results)} results from {engine}")
            except Exception as e:
                logger.error(f"Search failed for {engine}: {e}")
            
            time.sleep(self.delay)
        
        return all_results
    
    def batch_search(
        self, 
        queries: List[str], 
        num_results: int = 10
    ) -> Dict[str, List[SearchResult]]:
        """
        批量搜索
        
        Args:
            queries: 查询列表
            num_results: 每个查询返回的结果数
            
        Returns:
            {query: [results]} 字典
        """
        results_dict = {}
        for query in queries:
            results_dict[query] = self.search(query, num_results)
            time.sleep(self.delay)
        
        return results_dict

