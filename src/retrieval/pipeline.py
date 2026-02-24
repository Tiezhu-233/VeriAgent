"""
Retrieval Pipeline - 瀹屾暣鐨勬绱㈡祦绋?
浠?query_gen 杈撳嚭 -> 鎼滅储API -> 鍐呭鎶撳彇 -> 杩囨护閲嶆帓 -> 杈撳嚭
"""
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
import logging
from tqdm import tqdm
from datetime import datetime

from .search_api import SearchClient, SearchResult
from .fetcher import ContentFetcher, FetchedContent, ContentCleaner
from .reranker import ContentReranker, RankedDocument

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    """Single retrieval result."""
    id: str
    claim: str
    query_keywords: str
    query_question: str
    source_hint: str
    search_results: List[Dict[str, Any]] = field(default_factory=list)
    fetched_contents: List[Dict[str, Any]] = field(default_factory=list)
    reranked_documents: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "pending"
    error: str = ""
    timestamp: str = ""


class RetrievalPipeline:
    """Retrieval pipeline."""
    
    def __init__(self, config: Dict[str, Any]):
        """
        Args:
            config: 绠￠亾閰嶇疆
                {
                    "search": {...},      # 鎼滅储API閰嶇疆
                    "fetch": {...},        # 鍐呭鎶撳彇閰嶇疆
                    "rerank": {...},       # 閲嶆帓搴忛厤缃?
                    "output_dir": "...",   # 杈撳嚭鐩綍
                    "num_results": 10,     # 姣忎釜鏌ヨ鐨勭粨鏋滄暟
                    "fetch_content": True, # 鏄惁鎶撳彇瀹屾暣鍐呭
                }
        """
        self.config = config
        self.num_results = config.get("num_results", 10)
        self.fetch_content = config.get("fetch_content", True)
        self.max_fetch_candidates = max(
            self.num_results,
            int(config.get("max_fetch_candidates", self.num_results))
        )
        self.enable_snippet_fallback = bool(config.get("snippet_fallback", True))
        
        # 鍒濆鍖栫粍浠?
        self.search_client = SearchClient(config.get("search", {}))
        self.content_fetcher = ContentFetcher(config.get("fetch", {}))
        self.reranker = ContentReranker(config.get("rerank", {}))
        self.cleaner = ContentCleaner()
        
        # 杈撳嚭鐩綍
        self.output_dir = Path(config.get("output_dir", "./data/retrieval_results"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_predictions(self, filepath: str) -> List[Dict[str, Any]]:
        """
        鍔犺浇 test_predictions.jsonl 鏂囦欢
        
        Args:
            filepath: predictions鏂囦欢璺緞
            
        Returns:
            棰勬祴鏁版嵁鍒楄〃
        """
        predictions = []
        with open(filepath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    predictions.append(data)
                except json.JSONDecodeError as e:
                    logger.warning(f"JSON parse error: {e}")
        
        logger.info(f"Loaded {len(predictions)} predictions")
        return predictions
    
    def extract_query_from_prediction(self, prediction: Dict[str, Any]) -> Dict[str, str]:
        """
        浠庨娴嬬粨鏋滀腑鎻愬彇鏌ヨ淇℃伅
        
        Args:
            prediction: 鍗曟潯棰勬祴鏁版嵁
            
        Returns:
            {"keywords": ..., "question": ..., "source_hint": ..., "claim": ...}
        """
        # 鎻愬彇claim
        claim = ""
        for msg in prediction.get("prompt_messages", []):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if "Claim:" in content:
                    claim = content.split("Claim:")[1].split("\n")[0].strip()
                    break
        
        # 鎻愬彇棰勬祴鐨勬煡璇?
        pred_json = prediction.get("pred_json")
        
        if pred_json and isinstance(pred_json, dict):
            return {
                "keywords": pred_json.get("keywords", ""),
                "question": pred_json.get("question", ""),
                "source_hint": pred_json.get("source_hint", ""),
                "claim": claim
            }
        
        # 濡傛灉pred_json涓虹┖,灏濊瘯浠巔red_text瑙ｆ瀽
        pred_text = prediction.get("pred_text", "")
        try:
            parsed = json.loads(pred_text)
            return {
                "keywords": parsed.get("keywords", ""),
                "question": parsed.get("question", ""),
                "source_hint": parsed.get("source_hint", ""),
                "claim": claim
            }
        except:
            # 鏃犳硶瑙ｆ瀽,浣跨敤鍘熸枃浣滀负鍏抽敭璇?
            return {
                "keywords": pred_text[:200] if pred_text else claim,
                "question": "",
                "source_hint": "",
                "claim": claim
            }
    
    def process_single(
        self, 
        prediction: Dict[str, Any], 
        fetch_full_content: bool = True
    ) -> RetrievalResult:
        """
        澶勭悊鍗曟潯棰勬祴
        
        Args:
            prediction: 棰勬祴鏁版嵁
            fetch_full_content: 鏄惁鎶撳彇瀹屾暣缃戦〉鍐呭
            
        Returns:
            RetrievalResult
        """
        pred_id = prediction.get("id", "")
        
        # 1. 鎻愬彇鏌ヨ
        query_info = self.extract_query_from_prediction(prediction)
        
        result = RetrievalResult(
            id=pred_id,
            claim=query_info["claim"],
            query_keywords=query_info["keywords"],
            query_question=query_info["question"],
            source_hint=query_info["source_hint"],
            timestamp=datetime.now().isoformat()
        )
        
        # 2. 鏋勫缓鎼滅储鏌ヨ
        # 浣跨敤 keywords 浣滀负涓昏鏌ヨ
        search_query = query_info["keywords"]
        
        # 濡傛灉鍏抽敭璇嶅寘鍚涓煡璇?鐢▅鍒嗛殧),鍒嗗埆鎼滅储
        queries = [q.strip() for q in search_query.split("|") if q.strip()]
        
        if not queries:
            result.status = "error"
            result.error = "No valid search query"
            return result
        
        # 3. 鎵ц鎼滅储
        all_search_results = []
        for query in queries[:3]:  # 鏈€澶?涓煡璇?
            try:
                results = self.search_client.search(query, self.num_results)
                all_search_results.extend(results)
            except Exception as e:
                logger.error(f"Search error for query '{query}': {e}")
        
        if not all_search_results:
            result.status = "error"
            result.error = "No search results"
            return result
        
        # 鍘婚噸
        seen_urls = set()
        unique_results = []
        for sr in all_search_results:
            if sr.url not in seen_urls:
                seen_urls.add(sr.url)
                unique_results.append(sr)
        
        result.search_results = [
            {"url": sr.url, "title": sr.title, "snippet": sr.snippet, "rank": sr.rank}
            for sr in unique_results
        ]
        
        # 4. 鎶撳彇鍐呭 (鍙€?
        documents = []
        if fetch_full_content and self.fetch_content:
            fetch_candidates = unique_results[:self.max_fetch_candidates]
            urls = [sr.url for sr in fetch_candidates]
            search_by_url = {sr.url: sr for sr in fetch_candidates}
            fetched_ok_urls = set()
            fetched = self.content_fetcher.fetch_urls(urls)
            
            for fc in fetched:
                # Only keep fetches that returned usable text.
                if fc.success and (fc.text or "").strip():
                    fetched_ok_urls.add(fc.url)
                    source = search_by_url.get(fc.url)
                    documents.append({
                        "url": fc.url,
                        "title": fc.title,
                        "text": fc.text,
                        "snippet": next(
                            (sr.snippet for sr in unique_results if sr.url == fc.url),
                            ""
                        ),
                        "word_count": fc.word_count,
                        "rank": source.rank if source else 0
                    })
                    result.fetched_contents.append({
                        "url": fc.url,
                        "title": fc.title,
                        "text": fc.text[:1000] + "..." if len(fc.text) > 1000 else fc.text,
                        "word_count": fc.word_count
                    })

            # Fallback to search snippets for blocked/unfetchable URLs.
            if self.enable_snippet_fallback:
                for sr in fetch_candidates:
                    if sr.url in fetched_ok_urls:
                        continue
                    snippet_text = (sr.snippet or "").strip()
                    if not snippet_text:
                        continue
                    documents.append({
                        "url": sr.url,
                        "title": sr.title,
                        "text": snippet_text,
                        "snippet": snippet_text,
                        "rank": sr.rank,
                        "fallback": "snippet_only"
                    })
        else:
            # 浠呬娇鐢ㄦ悳绱㈢粨鏋滅殑snippet
            documents = [
                {
                    "url": sr.url,
                    "title": sr.title,
                    "text": sr.snippet,
                    "snippet": sr.snippet,
                    "rank": sr.rank
                }
                for sr in unique_results
            ]
        
        # 5. 閲嶆帓搴?
        if documents:
            combined_query = f"{query_info['question']} {query_info['keywords']}"
            reranked = self.reranker.rerank(
                combined_query, 
                documents, 
                claim=query_info["claim"]
            )
            
            result.reranked_documents = [
                {
                    "url": doc.url,
                    "title": doc.title,
                    "text": doc.text[:500] if doc.text else "",
                    "snippet": doc.snippet,
                    "final_score": doc.final_score,
                    "relevance_score": doc.relevance_score,
                    "credibility_score": doc.credibility_score,
                    "source_type": doc.source_type
                }
                for doc in reranked
            ]
        
        result.status = "success"
        return result
    
    def process_batch(
        self, 
        predictions: List[Dict[str, Any]],
        output_file: Optional[str] = None,
        resume: bool = True
    ) -> List[RetrievalResult]:
        """
        鎵归噺澶勭悊棰勬祴
        
        Args:
            predictions: 棰勬祴鏁版嵁鍒楄〃
            output_file: 杈撳嚭鏂囦欢璺緞
            resume: 鏄惁浠庝笂娆′腑鏂缁х画
            
        Returns:
            澶勭悊缁撴灉鍒楄〃
        """
        if output_file is None:
            output_file = self.output_dir / "retrieval_results.jsonl"
        
        # 妫€鏌ュ凡澶勭悊鐨処D
        processed_ids = set()
        if resume and Path(output_file).exists():
            with open(output_file, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        data = json.loads(line)
                        processed_ids.add(data.get("id", ""))
                    except:
                        continue
            logger.info(f"Resume from {len(processed_ids)} processed items")
        
        results = []
        
        with open(output_file, "a", encoding="utf-8") as f:
            for pred in tqdm(predictions, desc="Processing"):
                pred_id = pred.get("id", "")
                
                # 璺宠繃宸插鐞?
                if pred_id in processed_ids:
                    continue
                
                try:
                    result = self.process_single(pred)
                    results.append(result)
                    
                    # 鍐欏叆鏂囦欢
                    f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                    f.flush()
                    
                except Exception as e:
                    logger.error(f"Error processing {pred_id}: {e}")
                    error_result = RetrievalResult(
                        id=pred_id,
                        claim="",
                        query_keywords="",
                        query_question="",
                        source_hint="",
                        status="error",
                        error=str(e),
                        timestamp=datetime.now().isoformat()
                    )
                    f.write(json.dumps(asdict(error_result), ensure_ascii=False) + "\n")
                    f.flush()
        
        logger.info(f"Processed {len(results)} items, saved to {output_file}")
        return results
    
    async def process_batch_async(
        self, 
        predictions: List[Dict[str, Any]]
    ) -> List[RetrievalResult]:
        """寮傛鎵归噺澶勭悊 (鍔犻€熷唴瀹规姄鍙?"""
        # TODO: 瀹炵幇寮傛鐗堟湰
        pass


def create_default_config() -> Dict[str, Any]:
    """鍒涘缓榛樿閰嶇疆"""
    return {
        "search": {
            "engines": ["duckduckgo"],  # or ["google", "bing", "serpapi"]
            "duckduckgo": {
                "enabled": True
            },
            "serpapi": {
                "api_key": "YOUR_SERPAPI_KEY",
                "engine": "google"
            },
            # "google": {
            #     "api_key": "YOUR_GOOGLE_API_KEY",
            #     "cx": "YOUR_SEARCH_ENGINE_ID"
            # },
            # "bing": {
            #     "api_key": "YOUR_BING_API_KEY"
            # },
            "delay": 1.0,
            "results_per_engine": 10
        },
        "fetch": {
            "timeout": 30,
            "max_workers": 5,
            "max_content_length": 50000,
            "min_paragraph_length": 50
        },
        "rerank": {
            "strategy": "hybrid",  # bm25, embedding, hybrid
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
        },
        "output_dir": "./data/retrieval_results",
        "num_results": 10,
        "fetch_content": True,
        "max_fetch_candidates": 20,
        "snippet_fallback": True
    }


def main():
    """涓诲嚱鏁?- 绀轰緥鐢ㄦ硶"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Retrieval Pipeline")
    parser.add_argument(
        "--input", 
        type=str, 
        default="./src/query_gen/data/query_gen_splits/test_predictions.jsonl",
        help="Input predictions file"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="./data/retrieval_results/retrieval_results.jsonl",
        help="Output file"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default=None,
        help="Config file path (YAML)"
    )
    parser.add_argument(
        "--no-fetch", 
        action="store_true",
        help="Don't fetch full page content, only use snippets"
    )
    
    args = parser.parse_args()
    
    # 鍔犺浇閰嶇疆
    if args.config:
        import yaml
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)
    else:
        config = create_default_config()
    
    config["fetch_content"] = not args.no_fetch
    
    # 璁剧疆鏃ュ織
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 鍒涘缓绠￠亾
    pipeline = RetrievalPipeline(config)
    
    # 鍔犺浇棰勬祴
    predictions = pipeline.load_predictions(args.input)
    
    # 鎵归噺澶勭悊
    results = pipeline.process_batch(predictions, args.output)
    
    print(f"Done! Processed {len(results)} items.")


if __name__ == "__main__":
    main()

