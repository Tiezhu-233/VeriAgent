"""
Content Reranker - 内容过滤与重排序
支持多种重排序策略:
1. 关键词匹配 (BM25)
2. 语义相似度 (Embedding)
3. LLM重排序
4. 来源可信度
"""
import re
import math
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import Counter
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class RankedDocument:
    """重排序后的文档"""
    url: str
    title: str
    text: str
    snippet: str
    original_rank: int
    final_score: float
    relevance_score: float = 0.0
    credibility_score: float = 0.0
    source_type: str = ""  # official, news, academic, other
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseReranker(ABC):
    """重排序器基类"""
    
    @abstractmethod
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]]
    ) -> List[RankedDocument]:
        pass


class BM25Reranker(BaseReranker):
    """基于BM25的关键词匹配重排序"""
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
    
    def _tokenize(self, text: str) -> List[str]:
        """简单分词"""
        return re.findall(r'\b\w+\b', text.lower())
    
    def _compute_idf(self, docs: List[List[str]]) -> Dict[str, float]:
        """计算IDF"""
        N = len(docs)
        df = Counter()
        for doc in docs:
            unique_terms = set(doc)
            for term in unique_terms:
                df[term] += 1
        
        idf = {}
        for term, freq in df.items():
            idf[term] = math.log((N - freq + 0.5) / (freq + 0.5) + 1)
        
        return idf
    
    def _compute_bm25(
        self, 
        query_terms: List[str], 
        doc_terms: List[str], 
        idf: Dict[str, float],
        avgdl: float
    ) -> float:
        """计算BM25分数"""
        score = 0.0
        doc_len = len(doc_terms)
        term_freqs = Counter(doc_terms)
        
        for term in query_terms:
            if term not in term_freqs:
                continue
            
            tf = term_freqs[term]
            term_idf = idf.get(term, 0)
            
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / avgdl)
            score += term_idf * numerator / denominator
        
        return score
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]]
    ) -> List[RankedDocument]:
        """
        使用BM25重排序
        
        Args:
            query: 查询文本
            documents: 文档列表,每个包含 url, title, text, snippet, rank
            
        Returns:
            重排序后的文档列表
        """
        if not documents:
            return []
        
        query_terms = self._tokenize(query)
        
        # 对每个文档进行分词
        doc_tokens = []
        for doc in documents:
            text = f"{doc.get('title', '')} {doc.get('text', '')} {doc.get('snippet', '')}"
            doc_tokens.append(self._tokenize(text))
        
        # 计算IDF
        idf = self._compute_idf(doc_tokens)
        
        # 计算平均文档长度
        avgdl = sum(len(d) for d in doc_tokens) / len(doc_tokens) if doc_tokens else 1
        
        # 计算BM25分数
        ranked_docs = []
        for i, doc in enumerate(documents):
            score = self._compute_bm25(query_terms, doc_tokens[i], idf, avgdl)
            
            ranked_docs.append(RankedDocument(
                url=doc.get("url", ""),
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                snippet=doc.get("snippet", ""),
                original_rank=doc.get("rank", i),
                final_score=score,
                relevance_score=score
            ))
        
        # 按分数排序
        ranked_docs.sort(key=lambda x: x.final_score, reverse=True)
        
        return ranked_docs


class EmbeddingReranker(BaseReranker):
    """基于语义嵌入的重排序 (使用sentence-transformers)"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
    
    def _load_model(self):
        """延迟加载模型"""
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Loaded embedding model: {self.model_name}")
            except ImportError:
                logger.error("sentence-transformers not installed")
                raise
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]]
    ) -> List[RankedDocument]:
        """使用语义相似度重排序"""
        if not documents:
            return []
        
        self._load_model()
        
        # 准备文本
        doc_texts = []
        for doc in documents:
            text = f"{doc.get('title', '')} {doc.get('snippet', '')}"[:512]
            doc_texts.append(text)
        
        # 计算嵌入
        query_embedding = self.model.encode(query)
        doc_embeddings = self.model.encode(doc_texts)
        
        # 计算余弦相似度
        from numpy import dot
        from numpy.linalg import norm
        
        ranked_docs = []
        for i, doc in enumerate(documents):
            similarity = dot(query_embedding, doc_embeddings[i]) / (
                norm(query_embedding) * norm(doc_embeddings[i])
            )
            
            ranked_docs.append(RankedDocument(
                url=doc.get("url", ""),
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                snippet=doc.get("snippet", ""),
                original_rank=doc.get("rank", i),
                final_score=float(similarity),
                relevance_score=float(similarity)
            ))
        
        ranked_docs.sort(key=lambda x: x.final_score, reverse=True)
        return ranked_docs


class CredibilityScorer:
    """来源可信度评分器"""
    
    # 可信来源域名及其分数
    TRUSTED_DOMAINS = {
        # 官方政府来源
        "gov.uk": 1.0,
        "ons.gov.uk": 1.0,
        "parliament.uk": 1.0,
        "legislation.gov.uk": 1.0,
        "bankofengland.co.uk": 1.0,
        
        # 权威媒体
        "bbc.co.uk": 0.9,
        "bbc.com": 0.9,
        "reuters.com": 0.9,
        "ft.com": 0.85,
        "economist.com": 0.85,
        "theguardian.com": 0.8,
        
        # 学术来源
        "ncbi.nlm.nih.gov": 0.95,
        "nature.com": 0.95,
        "sciencedirect.com": 0.9,
        "arxiv.org": 0.85,
        
        # 事实核查
        "fullfact.org": 0.95,
        "factcheck.org": 0.9,
        "snopes.com": 0.85,
    }
    
    def __init__(self, custom_domains: Optional[Dict[str, float]] = None):
        self.domains = self.TRUSTED_DOMAINS.copy()
        if custom_domains:
            self.domains.update(custom_domains)
    
    def score(self, url: str) -> Tuple[float, str]:
        """
        计算URL的可信度分数
        
        Returns:
            (score, source_type)
        """
        from urllib.parse import urlparse
        domain = urlparse(url).netloc.lower()
        
        # 移除www前缀
        if domain.startswith("www."):
            domain = domain[4:]
        
        # 检查完整域名
        if domain in self.domains:
            score = self.domains[domain]
            source_type = self._classify_source(domain)
            return score, source_type
        
        # 检查父域名
        parts = domain.split(".")
        for i in range(len(parts) - 1):
            parent = ".".join(parts[i:])
            if parent in self.domains:
                score = self.domains[parent]
                source_type = self._classify_source(parent)
                return score, source_type
        
        # 默认分数
        return 0.5, "other"
    
    def _classify_source(self, domain: str) -> str:
        """分类来源类型"""
        if "gov" in domain or "parliament" in domain:
            return "official"
        elif domain in ["bbc.co.uk", "bbc.com", "reuters.com", "ft.com"]:
            return "news"
        elif "ncbi" in domain or "nature" in domain or "arxiv" in domain:
            return "academic"
        elif "fullfact" in domain or "factcheck" in domain:
            return "factcheck"
        return "other"


class ContentFilter:
    """内容过滤器"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.min_text_length = self.config.get("min_text_length", 100)
        self.max_text_length = self.config.get("max_text_length", 50000)
        self.blocked_domains = set(self.config.get("blocked_domains", []))
        
        # 质量过滤关键词
        self.low_quality_indicators = [
            "404", "page not found", "access denied", 
            "subscribe to continue", "cookie policy"
        ]
    
    def filter(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        过滤低质量文档
        
        Args:
            documents: 原始文档列表
            
        Returns:
            过滤后的文档列表
        """
        filtered = []
        
        for doc in documents:
            # 检查URL
            url = doc.get("url", "")
            from urllib.parse import urlparse
            domain = urlparse(url).netloc.lower()
            
            if domain in self.blocked_domains:
                logger.info(f"ContentFilter: blocked domain: {domain}")
                continue
            
            # 检查文本长度
            text = doc.get("text", "")
            if len(text) < self.min_text_length:
                logger.info(f"ContentFilter: short text ({len(text)} < {self.min_text_length}): {url[:80]}")
                continue
            
            # 检查低质量指标
            text_lower = text.lower()
            if any(indicator in text_lower for indicator in self.low_quality_indicators):
                logger.info(f"ContentFilter: low quality indicator found: {url[:80]}")
                continue
            
            filtered.append(doc)
        
        return filtered


class ContentReranker:
    """综合内容重排序器 - 结合多种策略"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Args:
            config: 重排序配置
                {
                    "strategy": "hybrid",  # bm25, embedding, llm, hybrid
                    "weights": {
                        "relevance": 0.6,
                        "credibility": 0.3,
                        "recency": 0.1
                    },
                    "top_k": 10,
                    "filter": {
                        "min_text_length": 100,
                        "blocked_domains": []
                    }
                }
        """
        self.config = config or {}
        self.strategy = self.config.get("strategy", "hybrid")
        self.weights = self.config.get("weights", {
            "relevance": 0.6,
            "credibility": 0.3,
            "recency": 0.1
        })
        self.top_k = self.config.get("top_k", 10)
        
        # 初始化组件
        self.bm25 = BM25Reranker()
        self.credibility_scorer = CredibilityScorer()
        self.content_filter = ContentFilter(self.config.get("filter", {}))
        
        # 延迟加载embedding reranker
        self._embedding_reranker = None
    
    @property
    def embedding_reranker(self):
        if self._embedding_reranker is None:
            self._embedding_reranker = EmbeddingReranker(
                self.config.get("embedding_model", "all-MiniLM-L6-v2")
            )
        return self._embedding_reranker
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]],
        claim: Optional[str] = None
    ) -> List[RankedDocument]:
        """
        重排序文档
        
        Args:
            query: 搜索查询 (keywords + question)
            documents: 原始文档列表
            claim: 原始声明 (用于相关性判断)
            
        Returns:
            重排序后的文档列表
        """
        # 1. 过滤低质量内容
        filtered_docs = self.content_filter.filter(documents)
        logger.info(f"Filtered: {len(documents)} -> {len(filtered_docs)} documents")
        
        if not filtered_docs:
            return []
        
        # 2. 根据策略重排序
        if self.strategy == "bm25":
            ranked = self.bm25.rerank(query, filtered_docs)
        elif self.strategy == "embedding":
            ranked = self.embedding_reranker.rerank(query, filtered_docs)
        elif self.strategy == "hybrid":
            ranked = self._hybrid_rerank(query, filtered_docs, claim)
        else:
            ranked = self.bm25.rerank(query, filtered_docs)
        
        # 3. 添加可信度分数
        for doc in ranked:
            cred_score, source_type = self.credibility_scorer.score(doc.url)
            doc.credibility_score = cred_score
            doc.source_type = source_type
            
            # 综合评分
            doc.final_score = (
                self.weights.get("relevance", 0.6) * doc.relevance_score +
                self.weights.get("credibility", 0.3) * doc.credibility_score
            )
        
        # 4. 最终排序
        ranked.sort(key=lambda x: x.final_score, reverse=True)
        
        return ranked[:self.top_k]
    
    def _hybrid_rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]],
        claim: Optional[str] = None
    ) -> List[RankedDocument]:
        """混合重排序策略"""
        # BM25分数
        bm25_ranked = {doc.url: doc for doc in self.bm25.rerank(query, documents)}
        
        # 归一化BM25分数
        if bm25_ranked:
            max_bm25 = max(d.relevance_score for d in bm25_ranked.values()) or 1
            for doc in bm25_ranked.values():
                doc.relevance_score /= max_bm25
        
        # 如果有claim,使用embedding计算与claim的相似度
        if claim and len(documents) > 0:
            try:
                embed_ranked = {
                    doc.url: doc 
                    for doc in self.embedding_reranker.rerank(claim, documents)
                }
                
                # 融合分数
                for url, doc in bm25_ranked.items():
                    if url in embed_ranked:
                        embed_score = embed_ranked[url].relevance_score
                        doc.relevance_score = 0.5 * doc.relevance_score + 0.5 * embed_score
            except Exception as e:
                logger.warning(f"Embedding rerank failed: {e}")
        
        return list(bm25_ranked.values())


class LLMReranker(BaseReranker):
    """使用LLM进行重排序 (可选)"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: LLM配置
                {
                    "provider": "openai",  # openai, azure, local
                    "model": "gpt-4o-mini",
                    "api_key": "..."
                }
        """
        self.config = config
        self.provider = config.get("provider", "openai")
        self.model = config.get("model", "gpt-4o-mini")
    
    def rerank(
        self, 
        query: str, 
        documents: List[Dict[str, Any]]
    ) -> List[RankedDocument]:
        """使用LLM判断文档相关性并重排序"""
        # 构建prompt
        prompt = self._build_prompt(query, documents)
        
        # 调用LLM
        scores = self._call_llm(prompt)
        
        # 构建结果
        ranked_docs = []
        for i, doc in enumerate(documents):
            ranked_docs.append(RankedDocument(
                url=doc.get("url", ""),
                title=doc.get("title", ""),
                text=doc.get("text", ""),
                snippet=doc.get("snippet", ""),
                original_rank=doc.get("rank", i),
                final_score=scores.get(i, 0.5),
                relevance_score=scores.get(i, 0.5)
            ))
        
        ranked_docs.sort(key=lambda x: x.final_score, reverse=True)
        return ranked_docs
    
    def _build_prompt(self, query: str, documents: List[Dict[str, Any]]) -> str:
        """构建LLM提示"""
        docs_text = ""
        for i, doc in enumerate(documents[:10]):  # 限制数量
            docs_text += f"\n[Doc {i}]\nTitle: {doc.get('title', '')[:100]}\nSnippet: {doc.get('snippet', '')[:200]}\n"
        
        return f"""Given the query: "{query}"

Rate the relevance of each document on a scale of 0-1.

Documents:
{docs_text}

Output a JSON object with document indices as keys and relevance scores as values.
Example: {{"0": 0.9, "1": 0.3, "2": 0.7}}
"""
    
    def _call_llm(self, prompt: str) -> Dict[int, float]:
        """调用LLM API"""
        import json
        
        if self.provider == "openai":
            import openai
            client = openai.OpenAI(api_key=self.config.get("api_key"))
            
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a relevance scoring assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=256
            )
            
            try:
                result = json.loads(response.choices[0].message.content)
                return {int(k): float(v) for k, v in result.items()}
            except:
                return {}
        
        return {}
