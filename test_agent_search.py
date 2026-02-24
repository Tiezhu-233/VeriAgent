#!/usr/bin/env python
"""
Diagnostic script: test the agent search pipeline step by step.

Run on HPC to pinpoint exactly where search results are lost:
  python test_agent_search.py

Each step tests one component independently so we can see which one fails.
"""

import os
import sys
import logging
import json
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.DEBUG,   # Use DEBUG to see ALL logs
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("test_agent_search")

TEST_CLAIM = "Private hospitals can register as a charity saving them up to 80% on their business rates."
TEST_QUERY = "Can private hospitals save up to 80% on their business rates by registering as charities?"


def load_agent_config():
    with open("config/agent_config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def step1_test_ddg_library():
    """Step 1: Test duckduckgo-search library directly."""
    print("\n" + "=" * 60)
    print("STEP 1: Test duckduckgo-search library directly")
    print("=" * 60)
    try:
        import duckduckgo_search
        print(f"  duckduckgo-search version: {duckduckgo_search.__version__}")
    except ImportError:
        print("  ERROR: duckduckgo-search not installed!")
        print("  Install with: pip install duckduckgo-search")
        return False
    except AttributeError:
        print("  duckduckgo-search installed (version unknown)")

    try:
        from duckduckgo_search import DDGS
        print(f"  DDGS class imported OK")
    except ImportError as e:
        print(f"  ERROR importing DDGS: {e}")
        return False

    # Test context manager
    try:
        with DDGS() as ddgs:
            print("  DDGS() context manager: OK")
            hits = list(ddgs.text(TEST_QUERY, max_results=3))
            print(f"  ddgs.text() returned {len(hits)} results")
            for i, h in enumerate(hits):
                print(f"    [{i+1}] {h.get('title', '?')[:60]}")
                print(f"        URL: {h.get('href', '?')}")
                print(f"        Snippet: {h.get('body', '?')[:80]}")
            return len(hits) > 0
    except TypeError as e:
        print(f"  DDGS() context manager failed (TypeError): {e}")
        print("  Trying without context manager...")
    except Exception as e:
        print(f"  DDGS() context manager failed: {type(e).__name__}: {e}")
        print("  Trying without context manager...")

    # Try without context manager (v7+ API)
    try:
        ddgs = DDGS()
        hits = list(ddgs.text(TEST_QUERY, max_results=3))
        print(f"  ddgs.text() (no context manager) returned {len(hits)} results")
        for i, h in enumerate(hits):
            print(f"    [{i+1}] {h.get('title', '?')[:60]}")
        return len(hits) > 0
    except Exception as e:
        print(f"  ERROR: {type(e).__name__}: {e}")
        return False


def step2_test_ddg_client():
    """Step 2: Test DuckDuckGoClient wrapper."""
    print("\n" + "=" * 60)
    print("STEP 2: Test DuckDuckGoClient wrapper")
    print("=" * 60)
    from src.retrieval.search_api import DuckDuckGoClient

    client = DuckDuckGoClient()
    print(f"  _use_lib = {client._use_lib}")

    results = client.search(TEST_QUERY, num_results=5)
    print(f"  search() returned {len(results)} SearchResult objects")
    for i, r in enumerate(results):
        print(f"    [{i+1}] {r.title[:60]}")
        print(f"        URL: {r.url}")
        print(f"        Snippet: {r.snippet[:80]}")
        print(f"        Source: {r.source}")
    return len(results) > 0


def step3_test_search_client():
    """Step 3: Test unified SearchClient with agent config."""
    print("\n" + "=" * 60)
    print("STEP 3: Test SearchClient with agent_config.yaml settings")
    print("=" * 60)
    from src.retrieval.search_api import SearchClient

    cfg = load_agent_config()
    search_cfg = cfg.get("search", {})
    print(f"  Search config: engines={search_cfg.get('engines')}, "
          f"delay={search_cfg.get('delay')}")

    client = SearchClient(search_cfg)
    print(f"  Initialized clients: {list(client.clients.keys())}")

    results = client.search(TEST_QUERY, num_results=5)
    print(f"  search() returned {len(results)} results")
    for i, r in enumerate(results):
        print(f"    [{i+1}] [{r.source}] {r.title[:60]}")
    return len(results) > 0


def step4_test_query_engine():
    """Step 4: Test AgentQueryEngine (expand + search + rerank)."""
    print("\n" + "=" * 60)
    print("STEP 4: Test AgentQueryEngine search_and_rerank")
    print("=" * 60)
    from src.retrieval.search_api import SearchClient
    from src.agent.query_engine import AgentQueryEngine

    cfg = load_agent_config()
    search_cfg = cfg.get("search", {})
    qe_cfg = cfg.get("query_engine", {})

    search_client = SearchClient(search_cfg)
    engine = AgentQueryEngine.from_config(qe_cfg)

    # Test expand
    queries = engine.expander.expand(TEST_CLAIM, TEST_QUERY)
    print(f"  Expanded queries ({len(queries)}):")
    for i, q in enumerate(queries):
        print(f"    [{i+1}] {q}")

    # Test search_and_rerank
    def search_fn(q, n):
        print(f"    >> search_fn called: query={q!r}, n={n}")
        res = search_client.search(q, num_results=n)
        print(f"    << search_fn returned {len(res)} results")
        return res

    formatted = engine.search_and_rerank(
        claim=TEST_CLAIM,
        model_query=TEST_QUERY,
        search_fn=search_fn,
        num_per_query=5,
        top_k=10,
    )
    print(f"\n  search_and_rerank returned {len(formatted)} results")
    for i, r in enumerate(formatted):
        print(f"    [{i+1}] {r.get('title', '?')[:60]}")
        print(f"        URL: {r.get('url', '?')}")
        print(f"        BM25: {r.get('bm25_score', '?')}")
    return len(formatted) > 0


def step5_test_tool_executor():
    """Step 5: Test ToolExecutor.execute('web_search', ...)."""
    print("\n" + "=" * 60)
    print("STEP 5: Test ToolExecutor web_search execution")
    print("=" * 60)
    from src.agent.tools import ToolExecutor
    from src.agent.query_engine import AgentQueryEngine

    cfg = load_agent_config()
    search_cfg = cfg.get("search", {})
    qe_cfg = cfg.get("query_engine", {})

    query_engine = None
    if qe_cfg.get("enabled", False):
        query_engine = AgentQueryEngine.from_config(qe_cfg)
        print(f"  QueryEngine enabled")
    else:
        print(f"  QueryEngine disabled")

    executor = ToolExecutor(
        search_config=search_cfg,
        max_searches=8,
        query_engine=query_engine,
    )
    executor.reset(claim=TEST_CLAIM)

    result = executor.execute("web_search", {"query": TEST_QUERY})
    print(f"\n  ToolResult:")
    print(f"    success: {result.success}")
    print(f"    data type: {type(result.data).__name__}")
    if isinstance(result.data, list):
        print(f"    data length: {len(result.data)}")
        for i, item in enumerate(result.data[:3]):
            if isinstance(item, dict):
                print(f"      [{i+1}] {item.get('title', '?')[:60]}")
                print(f"          URL: {item.get('url', '?')}")
    elif isinstance(result.data, dict):
        print(f"    data keys: {list(result.data.keys())}")
        if "note" in result.data:
            print(f"    note: {result.data['note']}")
    print(f"    error: {result.error or '(none)'}")

    # Check what _inject_forced_search would see
    accumulated = []
    if result.success and isinstance(result.data, list):
        for hit in result.data:
            if isinstance(hit, dict) and hit.get("url"):
                accumulated.append(hit)
    print(f"\n  Accumulated evidence (same logic as agent): {len(accumulated)} items")
    return len(accumulated) > 0


def main():
    print("=" * 60)
    print("  Agent Search Pipeline Diagnostic")
    print("=" * 60)
    print(f"Test claim: {TEST_CLAIM[:60]}...")
    print(f"Test query: {TEST_QUERY[:60]}...")

    results = {}

    # Run each step, continue even if earlier steps fail
    for step_fn in [
        step1_test_ddg_library,
        step2_test_ddg_client,
        step3_test_search_client,
        step4_test_query_engine,
        step5_test_tool_executor,
    ]:
        name = step_fn.__name__
        try:
            ok = step_fn()
            results[name] = "PASS" if ok else "FAIL (0 results)"
        except Exception as e:
            results[name] = f"ERROR: {type(e).__name__}: {e}"
            import traceback
            traceback.print_exc()

    # Summary
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for name, status in results.items():
        icon = "✓" if status == "PASS" else "✗"
        print(f"  {icon} {name}: {status}")

    # Identify the failing layer
    steps = list(results.keys())
    first_fail = None
    for s in steps:
        if results[s] != "PASS":
            first_fail = s
            break

    if first_fail:
        print(f"\n  >>> First failure at: {first_fail}")
        print(f"  >>> This is where the 0-evidence issue originates.")
    else:
        print(f"\n  >>> All steps passed! The issue may be intermittent or timing-related.")


if __name__ == "__main__":
    main()
