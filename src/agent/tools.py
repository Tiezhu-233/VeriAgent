"""
Agent Tool Definitions & Executor

Defines the tools available to the fact-checking agent and a ToolExecutor
that dispatches tool calls to real implementations (reusing existing
SearchClient and ContentFetcher).
"""

import logging
import re
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from src.retrieval.search_api import SearchClient, SearchResult
from src.retrieval.fetcher import ContentFetcher
from src.agent.query_engine import AgentQueryEngine

logger = logging.getLogger(__name__)


def _truncate_safely(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    cut = text[:max_chars]
    sentence_breaks = [cut.rfind(". "), cut.rfind("! "), cut.rfind("? "), cut.rfind("。")]
    sentence_idx = max(sentence_breaks)
    if sentence_idx >= int(max_chars * 0.6):
        return cut[:sentence_idx + 1].rstrip()
    space_idx = cut.rfind(" ")
    if space_idx >= int(max_chars * 0.8):
        return cut[:space_idx].rstrip()
    return cut.rstrip() + "..."


def _clean_justification(text: Any, max_chars: int = 3000) -> str:
    if text is None:
        return ""
    cleaned = str(text).strip()
    cleaned = re.sub(
        r'^\s*(?:(?:i\s+(?:apologize|apologise|am\s+sorry)|sorry)\b[^.\n]*[.\n]\s*)+',
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    cleaned = re.sub(
        r'^\s*here\s+is\s+the\s+(?:corrected|revised|updated)\s+response\s*:\s*',
        "",
        cleaned,
        flags=re.IGNORECASE,
    ).strip()
    if max_chars and len(cleaned) > max_chars:
        cleaned = _truncate_safely(cleaned, max_chars)
    return cleaned


# ---------------------------------------------------------------------------
# Tool schemas — one dict per tool, broadly following OpenAI/Qwen function-call
# format so the model can emit structured ```tool_call``` blocks.
# ---------------------------------------------------------------------------

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "web_search",
        "description": (
            "Search the web for information related to a claim or topic. "
            "Returns a list of search results with title, URL, and snippet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query to execute."
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (default 5)."
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "fetch_page_content",
        "description": (
            "Fetch and extract the main text content from a web page URL. "
            "Removes boilerplate (navigation, ads, scripts) and returns "
            "the article body text."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The URL of the web page to fetch."
                }
            },
            "required": ["url"]
        }
    },
    {
        "name": "verify_image",
        "description": (
            "Analyse the claim image using your vision capability. "
            "Describe what you see and check whether it supports or "
            "contradicts the claim."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "focus": {
                    "type": "string",
                    "description": (
                        "What aspect of the image to focus on "
                        "(e.g. 'text overlay', 'chart data', 'faces')."
                    )
                }
            },
            "required": []
        }
    },
    {
        "name": "submit_verdict",
        "description": (
            "Submit your final fact-check verdict after collecting enough "
            "evidence. This ends the agent loop."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["True", "False", "Mixture", "Unverifiable"],
                    "description": "The truthfulness verdict."
                },
                "justification": {
                    "type": "string",
                    "description": "A brief explanation citing the evidence."
                },
                "confidence": {
                    "type": "number",
                    "description": "Confidence score between 0 and 1."
                }
            },
            "required": ["verdict", "justification"]
        }
    },
]


def format_tools_for_prompt() -> str:
    """
    Render the tool list into a human-/model-readable block that is
    injected into the system prompt so the model knows what tools it
    can call and what parameters they accept.
    """
    parts = []
    for tool in TOOLS:
        params = tool["parameters"]["properties"]
        param_lines = []
        required = tool["parameters"].get("required", [])
        for pname, pinfo in params.items():
            req_tag = " (required)" if pname in required else " (optional)"
            param_lines.append(
                f"    - {pname} ({pinfo['type']}){req_tag}: {pinfo['description']}"
            )
        parts.append(
            f"### {tool['name']}\n"
            f"{tool['description']}\n"
            f"Parameters:\n" + "\n".join(param_lines)
        )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# ToolExecutor — dispatches tool_call dicts to real implementations
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    """Wrapper returned by ToolExecutor after running a tool."""
    tool_name: str
    success: bool
    data: Any = None
    error: str = ""


class ToolExecutor:
    """
    Receives tool-call dicts parsed from the model's output and delegates
    to real backends.

    Reuses:
      - ``SearchClient``  (from src.retrieval.search_api)
      - ``ContentFetcher`` (from src.retrieval.fetcher)
    """

    def __init__(
        self,
        search_config: Dict[str, Any],
        fetch_config: Optional[Dict[str, Any]] = None,
        max_searches: int = 8,
        query_engine: Optional[AgentQueryEngine] = None,
    ):
        """
        Args:
            search_config: Config dict forwarded to ``SearchClient``.
            fetch_config:  Config dict forwarded to ``ContentFetcher``.
            max_searches:  Hard cap on total web_search calls per episode.
            query_engine:  Optional AgentQueryEngine for query expansion + reranking.
        """
        self.search_client = SearchClient(search_config)
        self.fetcher = ContentFetcher(fetch_config)
        self.max_searches = max_searches
        self.query_engine = query_engine

        # Runtime state (reset per episode via reset())
        self._search_count = 0
        self._current_claim: str = ""
        self._fetch_count = 0
        self._evidence_items = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reset(self, claim: str = "") -> None:
        """Reset per-episode state. Pass the current claim for query expansion."""
        self._search_count = 0
        self._current_claim = claim
        self._fetch_count = 0
        self._evidence_items = 0

    @property
    def search_count(self) -> int:
        """Read-only search call count for the current episode."""
        return self._search_count

    @property
    def fetch_count(self) -> int:
        """Read-only page-fetch count for the current episode."""
        return self._fetch_count

    def execute(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Dispatch a single tool call.

        Args:
            tool_name:  Name of the tool (must match one in TOOLS).
            arguments:  Keyword arguments parsed from model output.

        Returns:
            ``ToolResult`` with success flag + data or error.
        """
        dispatch = {
            "web_search": self._exec_web_search,
            "fetch_page_content": self._exec_fetch_page,
            "verify_image": self._exec_verify_image,
            "submit_verdict": self._exec_submit_verdict,
        }

        handler = dispatch.get(tool_name)
        if handler is None:
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name}"
            )

        try:
            return handler(arguments)
        except Exception as exc:
            logger.exception("Tool %s raised an exception", tool_name)
            return ToolResult(
                tool_name=tool_name,
                success=False,
                error=str(exc)
            )

    # ------------------------------------------------------------------
    # Individual tool handlers
    # ------------------------------------------------------------------

    def _exec_web_search(self, args: Dict[str, Any]) -> ToolResult:
        # Model sometimes uses "title" or "text" instead of "query"
        query = args.get("query", "") or args.get("title", "") or args.get("text", "")
        if not query:
            # Last resort: use the first string value found
            for v in args.values():
                if isinstance(v, str) and len(v) > 3:
                    query = v
                    break
        num_results = args.get("num_results", 5)

        if self._search_count >= self.max_searches:
            return ToolResult(
                tool_name="web_search",
                success=False,
                error=(
                    f"Search quota exhausted ({self.max_searches} searches). "
                    "Please submit your verdict with the evidence collected so far."
                ),
            )

        self._search_count += 1
        logger.info("web_search #%d: query=%r, num_results=%d", self._search_count, query[:80], num_results)

        # --- Use AgentQueryEngine when available ---
        if self.query_engine and self._current_claim:
            try:
                logger.info("Using QueryEngine for search (claim=%r)", self._current_claim[:60])
                formatted = self.query_engine.search_and_rerank(
                    claim=self._current_claim,
                    model_query=query,
                    search_fn=lambda q, n: self.search_client.search(q, num_results=n),
                    num_per_query=num_results,
                    top_k=num_results * 2,
                )
                if formatted:
                    logger.info(
                        "QueryEngine returned %d results (queries expanded from %r)",
                        len(formatted), query[:60]
                    )
                    self._evidence_items += len(formatted)
                    return ToolResult(tool_name="web_search", success=True, data=formatted)
                else:
                    logger.warning(
                        "QueryEngine returned 0 results for query=%r — "
                        "falling back to direct search", query[:60]
                    )
            except Exception as exc:
                logger.warning("QueryEngine failed, falling back to direct search: %s", exc)
        else:
            logger.info("No QueryEngine — using direct search")

        # --- Standard single-query search (fallback) ---
        logger.info("Direct search fallback: query=%r", query[:80])
        results: List[SearchResult] = self.search_client.search(
            query, num_results=num_results
        )
        logger.info("Direct search returned %d results", len(results))

        formatted = [
            {
                "title": r.title,
                "url": r.url,
                "snippet": r.snippet,
                "source_engine": r.source,
            }
            for r in results
        ]

        if not formatted:
            return ToolResult(
                tool_name="web_search",
                success=True,
                data=[],
            )

        self._evidence_items += len(formatted)
        return ToolResult(tool_name="web_search", success=True, data=formatted)

    def _exec_fetch_page(self, args: Dict[str, Any]) -> ToolResult:
        url = args.get("url", "")
        if not url:
            return ToolResult(
                tool_name="fetch_page_content",
                success=False,
                error="Missing required parameter: url"
            )

        content = self.fetcher.fetch_url(url)

        if not content.success:
            return ToolResult(
                tool_name="fetch_page_content",
                success=False,
                error=content.error
            )

        self._fetch_count += 1
        return ToolResult(
            tool_name="fetch_page_content",
            success=True,
            data={
                "url": content.url,
                "title": content.title,
                "text": content.text[:3000],  # cap length sent back to model
                "domain": content.domain,
                "word_count": content.word_count,
            },
        )

    def _exec_verify_image(self, args: Dict[str, Any]) -> ToolResult:
        """
        verify_image is handled *inside* the agent loop by including the
        image in the next model call; the executor just acknowledges the
        request so the agent can proceed.
        """
        focus = args.get("focus", "general")
        return ToolResult(
            tool_name="verify_image",
            success=True,
            data={
                "status": "image_analysis_requested",
                "focus": focus,
                "note": (
                    "The image has been included in your context. "
                    "Describe what you observe."
                ),
            },
        )

    def _exec_submit_verdict(self, args: Dict[str, Any]) -> ToolResult:
        """
        submit_verdict returns the verdict payload; the agent loop
        detects the tool name and terminates.
        """
        # Guardrail: avoid verdicts that are based only on sparse snippets.
        if self._fetch_count < 1 and self._evidence_items < 5:
            return ToolResult(
                tool_name="submit_verdict",
                success=False,
                error=(
                    "Insufficient evidence to submit verdict. "
                    "Fetch at least one full page with fetch_page_content, "
                    "or gather more search evidence first."
                ),
            )

        verdict = args.get("verdict", "Unverifiable")
        justification = _clean_justification(args.get("justification", ""))
        confidence = args.get("confidence", 0.5)

        return ToolResult(
            tool_name="submit_verdict",
            success=True,
            data={
                "verdict": verdict,
                "justification": justification,
                "confidence": confidence,
            },
        )
