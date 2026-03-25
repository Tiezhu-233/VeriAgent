"""
Fact-Check Agent ReAct-style multi-turn reasoning loop.

The agent receives a claim (+ optional image), calls tools iteratively
(web_search 鈫?fetch_page_content 鈫?verify_image 鈥?, and submits a
final verdict via `submit_verdict`.
"""

import json
import re
import time
import logging
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

from src.agent.tools import (
    ToolExecutor,
    ToolResult,
    format_tools_for_prompt,
)
from src.agent.parser import AgentOutputParser
from src.agent.policy import AgentPolicy
from src.agent.loop import ensure_minimum_fetch
from src.reasoning.inference import RetrievedContext

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# System prompt template
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """\
You are a professional fact-checking agent. Your job is to determine whether
a given claim is **True**, **False**, **Mixture**, or **Unverifiable**.

## Workflow
1. Read the claim (and image, if provided).
2. Search the web for relevant evidence (use diverse, targeted queries).
3. IMPORTANT: After finding relevant search results, use `fetch_page_content`
   to read at least 1-2 full articles before drawing conclusions. Do NOT
   base your verdict only on search snippets.
4. After collecting enough evidence from actual sources, call
   `submit_verdict` with your final verdict and justification citing
   specific evidence.

## Available Tools
{tools_block}

## How to Call a Tool
Wrap your tool call in a fenced code block tagged `tool_call`.
The content MUST be valid JSON with "name" and "arguments" keys.

Example 鈥?search the web:
```tool_call
{{"name": "web_search", "arguments": {{"query": "UK crime statistics 2024"}}}}
```

Example 鈥?fetch a page:
```tool_call
{{"name": "fetch_page_content", "arguments": {{"url": "https://example.com/article"}}}}
```

Example 鈥?submit your verdict:
```tool_call
{{"name": "submit_verdict", "arguments": {{"verdict": "True", "justification": "Multiple official sources confirm..."}}}}
```

You may include reasoning text BEFORE the ```tool_call block.
Only ONE tool call per message. Do NOT put any text inside the code block
except the JSON object.

## Rules
- You MUST call `submit_verdict` to finish. Do NOT just state a verdict
  in plain text.
- Once you have reached a conclusion, your NEXT response MUST contain ONLY
  a single `submit_verdict` tool_call block (no prose before/after).
- Maximum {max_turns} turns. If you hit the limit, submit your best guess.
- Maximum {max_searches} web searches per claim.
- `needs_more_info` is allowed at most ONCE. After additional evidence is
  returned, you MUST submit a final verdict on your next response.
- If evidence remains incomplete, submit `Unverifiable` with the missing
  pieces listed briefly; do not loop indefinitely.
- Be concise in your reasoning 鈥?keep it under 150 words before the tool call.
- Cite specific evidence from fetched pages in your justification.
- If the image is relevant, call `verify_image` early.
- Use DIVERSE search queries 鈥?do not repeat similar searches.
- Do NOT use apology/refusal preambles (e.g., "I apologize", "I'm sorry").
"""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AgentTurn:
    """One turn in the agent conversation."""
    role: str                        # "user" | "assistant" | "tool"
    content: str                     # text body
    tool_call: Optional[Dict] = None # parsed tool call (assistant turns)
    tool_result: Optional[Dict] = None  # result payload (tool turns)


@dataclass
class AgentEpisode:
    """Full episode for one claim."""
    claim: str
    image_path: Optional[str] = None
    turns: List[AgentTurn] = field(default_factory=list)
    verdict: Optional[str] = None
    justification: Optional[str] = None
    confidence: float = 0.0
    num_searches: int = 0
    finished: bool = False


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class FactCheckAgent:
    """
    Orchestrates the ReAct loop:
      user prompt 鈫?model 鈫?parse tool_call 鈫?execute tool 鈫?feed result 鈫?鈥?
    until ``submit_verdict`` is called or ``max_turns`` is reached.
    """
    _TOOL_NAMES = {
        "web_search",
        "fetch_page_content",
        "verify_image",
        "submit_verdict",
    }

    def __init__(
        self,
        model_client,            # QwenToolCallingClient (or any compatible)
        tool_executor: ToolExecutor,
        max_turns: int = 10,
        max_searches: int = 8,
        verbose: bool = True,
        top_k_context: int = 5,
        max_context_length: int = 2000,
        force_initial_search: bool = True,
        verdict_prompt_style: str = "direct",
        use_tool_role: bool = False,
    ):
        """
        Args:
            model_client:         Object with a ``chat(messages) -> str`` method.
            tool_executor:        ``ToolExecutor`` instance (from tools.py).
            max_turns:            Hard limit on agent reasoning turns.
            max_searches:         Hard limit on web_search calls.
            verbose:              Print each turn to stdout.
            top_k_context:        Max number of evidence items to inject into prompts.
            max_context_length:   Max characters of evidence context per injection.
            force_initial_search: When True and a query_engine is present, run one
                                  search (query generated by the querygen model)
                                  BEFORE the first model turn so the agent always
                                  starts with web evidence rather than zero context.
            verdict_prompt_style: How to generate the final verdict.
                                  ``"react_rag"`` multi-turn ReAct loop where the
                                  FIRST user message uses the same RAG-format prompt
                                  as the training data (test_qwen_rag.json), with
                                  evidence already embedded.  The model can still
                                  call tools for additional searches. Best of both
                                  worlds when LoRA is loaded. **(recommended)**
                                  ``"direct"`` single-shot RAG-format inference
                                  that exactly matches the training data format.
                                  Best when LoRA is loaded and no follow-up needed.
                                  ``"react"`` original multi-turn ReAct tool-call
                                  loop with plain user prompt (use without LoRA).
            use_tool_role:       When True, inject tool results as role="tool"
                                  messages; when False keep legacy role="user"
                                  behaviour for compatibility.
        """
        self.client = model_client
        self.executor = tool_executor
        self.max_turns = max_turns
        self.max_searches = max_searches
        self.verbose = verbose
        self.top_k_context = top_k_context
        self.max_context_length = max_context_length
        self.force_initial_search = force_initial_search
        self.verdict_prompt_style = verdict_prompt_style
        self.use_tool_role = use_tool_role
        self.policy = AgentPolicy(max_turns=max_turns, use_tool_role=use_tool_role)
        self.output_parser = AgentOutputParser(tool_names=self._TOOL_NAMES)

        # Build system prompt once (tools block is static)
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            tools_block=format_tools_for_prompt(),
            max_turns=max_turns,
            max_searches=max_searches,
        )
        self.output_parser.log_parser_self_check(logger)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(
        self,
        claim: str,
        image_path: Optional[str] = None,
    ) -> AgentEpisode:
        """
        Run the full fact-checking episode for one claim.

        Args:
            claim:      The textual claim to verify.
            image_path: Optional local path to an associated image.

        Returns:
            ``AgentEpisode`` with verdict, justification, and full turn log.
        """
        self.executor.reset(claim=claim)
        episode = AgentEpisode(claim=claim, image_path=image_path)

        # ---- Build initial messages list (system + user) ----
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self.system_prompt},
        ]

        user_content = self._build_user_content(claim, image_path)
        messages.append({"role": "user", "content": user_content})
        episode.turns.append(AgentTurn(role="user", content=claim))

        consecutive_no_tool = 0          # track turns w/o a valid tool call
        all_assistant_texts: list = []   # accumulate all assistant texts for forced extraction
        accumulated_evidence: List[Dict[str, Any]] = []  # all search hits, for context injection
        seen_auto_queries: set = set()   # dedupe auto-search queries from needs_more_info
        nmi_stagnation_rounds = 0        # consecutive needs_more_info rounds without new evidence
        nmi_missing_query_rounds = 0     # consecutive needs_more_info rounds without parseable queries
        parse_fail_streak = 0            # consecutive turns with no parseable tool_call
        last_plain_verdict_label: Optional[str] = None
        same_plain_verdict_rounds = 0

        # ---- Evidence collection (pre-loop) ----
        # For all modes that need web evidence before the first model turn.
        if self.force_initial_search and self.executor.query_engine is not None:
            if self.verdict_prompt_style == "react_rag":
                # Collect evidence WITHOUT injecting fake assistant/tool turns.
                # The evidence will be folded directly into the initial user message.
                self._collect_evidence_only(claim, accumulated_evidence)
            else:
                # react / direct modes: inject evidence as tool-call turns in history.
                self._inject_forced_search(claim, messages, accumulated_evidence)

        # ---- react_rag mode: rebuild initial user message in RAG format ----
        # Replaces the plain "Please fact-check" user message with the same
        # RAG-format prompt used in training (test_qwen_rag.json), while
        # keeping the system prompt with tool definitions so the model can
        # still call web_search / fetch_page_content / submit_verdict.
        if self.verdict_prompt_style == "react_rag":
            rag_content = self._build_rag_user_content(
                claim, image_path, accumulated_evidence
            )
            # Replace the last user message (the plain one we just appended)
            for i in range(len(messages) - 1, -1, -1):
                if messages[i]["role"] == "user":
                    messages[i]["content"] = rag_content
                    break

        # ---- Direct verdict mode (single-shot RAG inference) ----
        if self.verdict_prompt_style == "direct":
            return self._run_direct(claim, image_path, episode, accumulated_evidence)

        # ---- ReAct loop (react / react_rag) ----
        for turn_idx in range(self.max_turns):
            if self.verbose:
                print(f"\n--- Turn {turn_idx + 1}/{self.max_turns} ---")

            # 1. Call model
            assistant_text = self.client.chat(messages)
            if self.verbose:
                print(f"[Assistant]\n{assistant_text[:600]}")

            all_assistant_texts.append(assistant_text)

            # 2. Parse tool_call from the response
            tool_call = self._parse_tool_call(assistant_text)

            # Strip hallucinated content after a tool_call block
            # (model sometimes generates fake results after the closing ```)
            clean_text = self._strip_post_tool_hallucination(assistant_text)

            episode.turns.append(
                AgentTurn(role="assistant", content=clean_text, tool_call=tool_call)
            )
            messages.append({"role": "assistant", "content": clean_text})

            if tool_call is None:
                consecutive_no_tool += 1
                parse_fail_streak += 1

                # If the model is *trying* to submit a verdict but formatting is broken,
                # do not route into needs_more_info auto-search (which can create junk
                # queries like "submit_verdict", "arguments"). Ask for a strict resend.
                if self._looks_like_submit_verdict_attempt(assistant_text):
                    resend_nudge = (
                        "I detected an attempted submit_verdict but the JSON was malformed.\n"
                        "Resend ONLY this exact format:\n"
                        "```tool_call\n"
                        '{"name":"submit_verdict","arguments":{"verdict":"True","justification":"your concise evidence-based reason","confidence":0.7}}\n'
                        "```\n"
                        "Use verdict from: True, False, Mixture, Unverifiable."
                    )
                    messages.append({"role": "user", "content": resend_nudge})
                    episode.turns.append(AgentTurn(role="user", content=resend_nudge))
                    parse_fail_streak = 0
                    continue

                # --- Check for needs_more_info with embedded search queries ---
                # The model may answer in RAG format without using tool_call
                # syntax. If it says "needs_more_info" and provides search
                # queries, we automatically execute them and feed back results.
                nmi_queries = self._parse_needs_more_info(assistant_text)
                if nmi_queries and self.executor.search_count < self.max_searches:
                    nmi_missing_query_rounds = 0
                    parse_fail_streak = 0
                    # Keep only unseen queries to avoid repeated no-op loops.
                    fresh_queries = []
                    for nq in nmi_queries:
                        key = re.sub(r"\s+", " ", nq.strip().lower())
                        if key and key not in seen_auto_queries:
                            seen_auto_queries.add(key)
                            fresh_queries.append(nq)

                    before_urls = {
                        h.get("url") for h in accumulated_evidence
                        if isinstance(h, dict) and h.get("url")
                    }

                    if self.verbose:
                        print(f"[needs_more_info] Auto-searching: {fresh_queries or nmi_queries}")
                    for nq in fresh_queries:
                        if self.executor.search_count >= self.max_searches:
                            break
                        sr = self.executor.execute("web_search", {"query": nq})
                        if sr.success and isinstance(sr.data, list):
                            for hit in sr.data:
                                if isinstance(hit, dict) and hit.get("url"):
                                    accumulated_evidence.append(hit)

                    after_urls = {
                        h.get("url") for h in accumulated_evidence
                        if isinstance(h, dict) and h.get("url")
                    }
                    new_evidence = len(after_urls - before_urls)
                    if new_evidence == 0:
                        nmi_stagnation_rounds += 1
                    else:
                        nmi_stagnation_rounds = 0

                    # Stop repeated search loops when no new evidence is added.
                    if nmi_stagnation_rounds >= 2:
                        evidence_block = self._build_evidence_context(
                            accumulated_evidence, claim,
                            top_k=self.top_k_context,
                            max_length=self.max_context_length,
                        )
                        loop_break_nudge = (
                            f"{evidence_block}\n\n"
                            "Additional searches are not yielding new evidence.\n"
                            "Submit your best verdict now using tool_call format:\n"
                            "```tool_call\n"
                            '{"name":"submit_verdict","arguments":{"verdict":"True","justification":"based on available evidence"}}\n'
                            "```"
                        )
                        messages.append({"role": "user", "content": loop_break_nudge})
                        episode.turns.append(AgentTurn(role="user", content=loop_break_nudge))
                        continue

                    # Feed new evidence back as a user message
                    evidence_block = self._build_evidence_context(
                        accumulated_evidence, claim,
                        top_k=self.top_k_context,
                        max_length=self.max_context_length,
                    )
                    followup = (
                        f"{evidence_block}\n\n"
                        "New evidence has been retrieved based on your queries. "
                        "Please re-evaluate the claim with all available evidence.\n"
                        "Begin your answer with exactly one label: True, False, or Mixture.\n"
                        "Then provide a brief explanation citing the evidence."
                    )
                    messages.append({"role": "user", "content": followup})
                    episode.turns.append(AgentTurn(role="user", content=followup))
                    consecutive_no_tool = 0  # reset we made progress
                    parse_fail_streak = 0
                    continue

                # needs_more_info was requested but no parseable queries were provided.
                # First round: force strict query format; second round: auto-generate
                # fallback queries and continue retrieval.
                needs_more_info_signal = bool(
                    re.search(r"\bneeds[_\s-]*more[_\s-]*info\b", assistant_text, re.IGNORECASE)
                )
                if (
                    needs_more_info_signal
                    and not nmi_queries
                    and self.executor.search_count < self.max_searches
                ):
                    nmi_missing_query_rounds += 1

                    if nmi_missing_query_rounds == 1:
                        strict_nmi_nudge = (
                            "You said needs_more_info but did not provide executable search queries.\n"
                            "Resend in EXACT format:\n"
                            "needs_more_info\n"
                            "Search Queries:\n"
                            "1. <query>\n"
                            "2. <query>"
                        )
                        messages.append({"role": "user", "content": strict_nmi_nudge})
                        episode.turns.append(AgentTurn(role="user", content=strict_nmi_nudge))
                        parse_fail_streak = 0
                        continue

                    # Round 2+: auto-generate fallback queries to avoid dead loops.
                    auto_queries: List[str] = []
                    try:
                        if self.executor.query_engine is not None:
                            expander = getattr(self.executor.query_engine, "expander", None)
                            if expander is not None and hasattr(expander, "expand"):
                                auto_queries = expander.expand(claim, "")[:2]
                            if (not auto_queries) and expander is not None and hasattr(expander, "best_query"):
                                q = expander.best_query(claim)
                                if q:
                                    auto_queries = [q]
                    except Exception as exc:
                        logger.warning("Auto-generate NMI queries failed: %s", exc)

                    if not auto_queries:
                        auto_queries = [claim[:80]]

                    fresh_queries = []
                    for nq in auto_queries:
                        key = re.sub(r"\s+", " ", nq.strip().lower())
                        if key and key not in seen_auto_queries:
                            seen_auto_queries.add(key)
                            fresh_queries.append(nq)

                    before_urls = {
                        h.get("url") for h in accumulated_evidence
                        if isinstance(h, dict) and h.get("url")
                    }

                    if self.verbose:
                        print(f"[needs_more_info] Auto-generated searches: {fresh_queries or auto_queries}")
                    for nq in fresh_queries or auto_queries[:1]:
                        if self.executor.search_count >= self.max_searches:
                            break
                        sr = self.executor.execute("web_search", {"query": nq})
                        if sr.success and isinstance(sr.data, list):
                            for hit in sr.data:
                                if isinstance(hit, dict) and hit.get("url"):
                                    accumulated_evidence.append(hit)

                    after_urls = {
                        h.get("url") for h in accumulated_evidence
                        if isinstance(h, dict) and h.get("url")
                    }
                    new_evidence = len(after_urls - before_urls)
                    if new_evidence == 0:
                        nmi_stagnation_rounds += 1
                    else:
                        nmi_stagnation_rounds = 0
                        nmi_missing_query_rounds = 0

                    evidence_block = self._build_evidence_context(
                        accumulated_evidence, claim,
                        top_k=self.top_k_context,
                        max_length=self.max_context_length,
                    )
                    followup = (
                        f"{evidence_block}\n\n"
                        "Additional evidence has been retrieved. "
                        "Please re-evaluate with concrete citations.\n"
                        "If still insufficient, return needs_more_info with EXACT format:\n"
                        "Search Queries:\n1. <query>\n2. <query>"
                    )
                    messages.append({"role": "user", "content": followup})
                    episode.turns.append(AgentTurn(role="user", content=followup))
                    consecutive_no_tool = 0
                    parse_fail_streak = 0
                    continue

                # Check if model stated a verdict in plain text (fallback).
                # To avoid premature early exits, only allow this near turn limit.
                allow_text_fallback = self._allow_text_fallback(
                    turn_idx=turn_idx,
                    consecutive_no_tool=consecutive_no_tool,
                )
                fallback_verdict = self._extract_plain_verdict(assistant_text)
                if fallback_verdict:
                    curr_label = fallback_verdict.get("verdict")
                    if curr_label and curr_label == last_plain_verdict_label:
                        same_plain_verdict_rounds += 1
                    else:
                        same_plain_verdict_rounds = 1
                        last_plain_verdict_label = curr_label
                else:
                    same_plain_verdict_rounds = 0
                    last_plain_verdict_label = None

                # Auto-converge: if the model repeats the same plain-text label
                # for 2 consecutive no-tool turns, synthesize submit_verdict.
                if fallback_verdict and same_plain_verdict_rounds >= 2:
                    fetched_ok = self._ensure_minimum_fetch(
                        claim=claim,
                        messages=messages,
                        episode=episode,
                        accumulated_evidence=accumulated_evidence,
                    )
                    if not fetched_ok:
                        # Keep convergence fast: if we already have enough
                        # evidence items for submit_verdict guardrails, submit
                        # directly instead of looping on repeated nudges.
                        evidence_items = getattr(self.executor, "_evidence_items", 0)
                        can_submit_without_fetch = evidence_items >= 5
                        if not can_submit_without_fetch:
                            logger.warning(
                                "Force-finalizing from repeated plain-text verdict "
                                "(same_label_rounds=%d, evidence_items=%d, fetch_count=%d)",
                                same_plain_verdict_rounds,
                                evidence_items,
                                getattr(self.executor, "fetch_count", 0),
                            )
                            episode.verdict = fallback_verdict.get("verdict", "Unverifiable")
                            episode.justification = AgentOutputParser.clean_justification(
                                fallback_verdict.get("justification") or assistant_text
                            )
                            episode.confidence = min(
                                fallback_verdict.get("confidence", 0.55),
                                0.5,
                            )
                            episode.finished = True
                            episode.num_searches = self.executor.search_count
                            return episode
                        logger.info(
                            "Minimum fetch unavailable, but evidence_items=%d; "
                            "proceeding with auto submit.",
                            evidence_items,
                        )

                    auto_justification = (
                        fallback_verdict.get("justification")
                        or AgentOutputParser.clean_justification(assistant_text)
                    )
                    auto_args = {
                        "verdict": fallback_verdict.get("verdict", "Unverifiable"),
                        "justification": auto_justification,
                        "confidence": fallback_verdict.get("confidence", 0.55),
                    }
                    auto_result = self.executor.execute("submit_verdict", auto_args)
                    if auto_result.success:
                        logger.info(
                            "Auto-submitted verdict after %d repeated plain-text labels: %s",
                            same_plain_verdict_rounds,
                            auto_args["verdict"],
                        )
                        episode.verdict = auto_result.data.get("verdict", "Unverifiable")
                        episode.justification = auto_result.data.get("justification", "")
                        episode.confidence = auto_result.data.get("confidence", 0.55)
                        episode.finished = True
                        episode.num_searches = self.executor.search_count
                        if self.verbose:
                            print(f"\n=== VERDICT (auto-submitted from repeated text): {episode.verdict} ===")
                            print(f"Justification: {episode.justification}")
                        return episode
                    # If guardrails still reject, feed error and continue loop.
                    tool_msg = self._format_tool_result(
                        auto_result,
                        claim=claim,
                        accumulated_evidence=accumulated_evidence,
                        top_k_context=self.top_k_context,
                        max_context_length=self.max_context_length,
                    )
                    tool_feedback = {"role": self._tool_feedback_role(), "content": tool_msg}
                    if tool_feedback["role"] == "tool":
                        tool_feedback["name"] = "submit_verdict"
                    messages.append(tool_feedback)
                    episode.turns.append(
                        AgentTurn(role="tool", content=tool_msg, tool_result=auto_result.data)
                    )
                    continue

                # Protocol recovery: repeated parse failures with a detectable
                # plain-text verdict should auto-submit rather than looping.
                if fallback_verdict and parse_fail_streak >= 2:
                    fetched_ok = self._ensure_minimum_fetch(
                        claim=claim,
                        messages=messages,
                        episode=episode,
                        accumulated_evidence=accumulated_evidence,
                    )
                    if not fetched_ok:
                        evidence_items = getattr(self.executor, "_evidence_items", 0)
                        if evidence_items < 5:
                            logger.warning(
                                "Force-finalizing after parse failures "
                                "(parse_fail_streak=%d, evidence_items=%d, fetch_count=%d)",
                                parse_fail_streak,
                                evidence_items,
                                getattr(self.executor, "fetch_count", 0),
                            )
                            episode.verdict = fallback_verdict.get("verdict", "Unverifiable")
                            episode.justification = AgentOutputParser.clean_justification(
                                fallback_verdict.get("justification") or assistant_text
                            )
                            episode.confidence = min(
                                fallback_verdict.get("confidence", 0.55),
                                0.5,
                            )
                            episode.finished = True
                            episode.num_searches = self.executor.search_count
                            return episode
                        logger.info(
                            "Protocol recovery submit without fetch; evidence_items=%d",
                            evidence_items,
                        )

                    auto_args = {
                        "verdict": fallback_verdict.get("verdict", "Unverifiable"),
                        "justification": (
                            fallback_verdict.get("justification")
                            or AgentOutputParser.clean_justification(assistant_text)
                        ),
                        "confidence": fallback_verdict.get("confidence", 0.55),
                    }
                    auto_result = self.executor.execute("submit_verdict", auto_args)
                    if auto_result.success:
                        logger.info(
                            "Auto-submitted verdict via protocol recovery after %d parse failures: %s",
                            parse_fail_streak,
                            auto_args["verdict"],
                        )
                        episode.verdict = auto_result.data.get("verdict", "Unverifiable")
                        episode.justification = auto_result.data.get("justification", "")
                        episode.confidence = auto_result.data.get("confidence", 0.55)
                        episode.finished = True
                        episode.num_searches = self.executor.search_count
                        return episode

                if fallback_verdict and allow_text_fallback:
                    # Enforce at least one full-page fetch before ending.
                    if not self._ensure_minimum_fetch(
                        claim=claim,
                        messages=messages,
                        episode=episode,
                        accumulated_evidence=accumulated_evidence,
                    ):
                        nudge = (
                            "Before finalizing, you MUST read at least one full source.\n"
                            "Call fetch_page_content on the most relevant URL, then submit_verdict."
                        )
                        messages.append({"role": "user", "content": nudge})
                        episode.turns.append(AgentTurn(role="user", content=nudge))
                        continue

                    logger.info("Extracted verdict from plain text (no tool_call)")
                    episode.verdict = fallback_verdict["verdict"]
                    episode.justification = fallback_verdict["justification"]
                    episode.confidence = fallback_verdict.get("confidence", 0.5)
                    episode.finished = True
                    episode.num_searches = self.executor.search_count
                    if self.verbose:
                        print(f"\n=== VERDICT (from text): {episode.verdict} ===")
                        print(f"Justification: {episode.justification}")
                    return episode

                # Forced submission: if model keeps repeating without
                # tool calls for 3+ consecutive turns, try aggressive
                # extraction from ALL accumulated text
                if consecutive_no_tool >= 3:
                    combined = "\n".join(all_assistant_texts)
                    forced = self._extract_plain_verdict(combined)
                    if forced and allow_text_fallback:
                        if not self._ensure_minimum_fetch(
                            claim=claim,
                            messages=messages,
                            episode=episode,
                            accumulated_evidence=accumulated_evidence,
                        ):
                            nudge = (
                                "You must fetch at least one full article before final verdict.\n"
                                "Use fetch_page_content now, then submit_verdict."
                            )
                            messages.append({"role": "user", "content": nudge})
                            episode.turns.append(AgentTurn(role="user", content=nudge))
                            continue
                        logger.info(
                            "Forced verdict extraction after %d consecutive "
                            "no-tool turns", consecutive_no_tool
                        )
                        episode.verdict = forced["verdict"]
                        episode.justification = forced["justification"]
                        episode.confidence = max(forced.get("confidence", 0.4), 0.4)
                        episode.finished = True
                        episode.num_searches = self.executor.search_count
                        if self.verbose:
                            print(f"\n=== VERDICT (forced from accumulated text): {episode.verdict} ===")
                            print(f"Justification: {episode.justification}")
                        return episode

                # Escalating nudge 鈥?more forceful in later turns
                # Include accumulated evidence context so model can reference
                # specific sources when writing its justification.
                if turn_idx >= self.max_turns - 3 or consecutive_no_tool >= 2:
                    evidence_block = self._build_evidence_context(
                        accumulated_evidence, claim,
                        top_k=self.top_k_context,
                        max_length=self.max_context_length,
                    )
                    nudge = (
                        f"{evidence_block}\n\n"
                        "You MUST submit your verdict NOW. You are running out of turns.\n"
                        "Use EXACTLY this format:\n\n"
                        "```tool_call\n"
                        '{"name": "submit_verdict", "arguments": {"verdict": "True", "justification": "your reasoning here"}}\n'
                        "```\n\n"
                        "Replace True with False, Mixture, or Unverifiable as appropriate."
                    )
                else:
                    nudge = (
                        "You did not call a tool. Please call a tool using the EXACT format below.\n\n"
                        "To search:\n"
                        "```tool_call\n"
                        '{"name": "web_search", "arguments": {"query": "your search query"}}\n'
                        "```\n\n"
                        "To submit your final answer:\n"
                        "```tool_call\n"
                        '{"name": "submit_verdict", "arguments": {"verdict": "True", "justification": "your reasoning"}}\n'
                        "```"
                    )
                messages.append({"role": "user", "content": nudge})
                episode.turns.append(AgentTurn(role="user", content=nudge))
                continue

            # Tool call found 鈥?reset consecutive counter
            consecutive_no_tool = 0
            parse_fail_streak = 0
            same_plain_verdict_rounds = 0
            last_plain_verdict_label = None
            nmi_missing_query_rounds = 0

            # 3. Check for terminal tool
            tool_name = tool_call["name"]
            tool_args = tool_call.get("arguments", {})

            if tool_name == "submit_verdict":
                result = self.executor.execute(tool_name, tool_args)
                if not result.success:
                    tool_msg = self._format_tool_result(
                        result,
                        claim=claim,
                        accumulated_evidence=accumulated_evidence,
                        top_k_context=self.top_k_context,
                        max_context_length=self.max_context_length,
                    )
                    tool_feedback = {"role": self._tool_feedback_role(), "content": tool_msg}
                    if tool_feedback["role"] == "tool":
                        tool_feedback["name"] = tool_name
                    messages.append(tool_feedback)
                    episode.turns.append(
                        AgentTurn(role="tool", content=tool_msg, tool_result=result.data)
                    )
                    continue
                episode.verdict = result.data.get("verdict", "Unverifiable")
                episode.justification = result.data.get("justification", "")
                episode.confidence = result.data.get("confidence", 0.5)
                episode.finished = True
                episode.num_searches = self.executor.search_count
                if self.verbose:
                    print(f"\n=== VERDICT: {episode.verdict} ===")
                    print(f"Justification: {episode.justification}")
                return episode

            # 4. Execute non-terminal tool
            result: ToolResult = self.executor.execute(tool_name, tool_args)

            # 5. Collect web_search hits into accumulated_evidence for context injection
            if tool_name == "web_search" and result.success and isinstance(result.data, list):
                for hit in result.data:
                    if isinstance(hit, dict) and hit.get("url"):
                        accumulated_evidence.append(hit)

            # 6. Format tool result and append
            # web_search results are rendered as structured evidence blocks
            # (RetrievedContext style) instead of raw JSON so the model can
            # read and reference them more naturally.
            tool_msg = self._format_tool_result(
                result,
                claim=claim,
                accumulated_evidence=accumulated_evidence,
                top_k_context=self.top_k_context,
                max_context_length=self.max_context_length,
            )
            tool_feedback = {"role": self._tool_feedback_role(), "content": tool_msg}
            if tool_feedback["role"] == "tool":
                tool_feedback["name"] = tool_name
            messages.append(tool_feedback)
            episode.turns.append(
                AgentTurn(role="tool", content=tool_msg, tool_result=result.data)
            )

            if self.verbose:
                print(f"[Tool: {tool_name}] success={result.success} "
                      f"(evidence pool: {len(accumulated_evidence)} items)")

        # ---- Max turns reached without verdict ----
        logger.warning("Max turns (%d) reached without submit_verdict", self.max_turns)
        # Ensure at least one full-page fetch before any terminal fallback.
        self._ensure_minimum_fetch(
            claim=claim,
            messages=messages,
            episode=episode,
            accumulated_evidence=accumulated_evidence,
        )
        # Last-ditch attempt: extract verdict from all accumulated text
        combined = "\n".join(all_assistant_texts)
        last_try = self._extract_plain_verdict(combined)
        if last_try:
            logger.info("Extracted verdict from accumulated text at max turns")
            episode.verdict = last_try["verdict"]
            episode.justification = last_try["justification"]
            episode.confidence = last_try.get("confidence", 0.4)
            episode.finished = True
        else:
            episode.verdict = "Unverifiable"
            episode.justification = "Agent reached max turns without submitting a verdict."
            episode.finished = False
        episode.num_searches = self.executor.search_count
        return episode

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_user_content(
        self,
        claim: str,
        image_path: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Build the standard initial user content for ReAct mode.
        """
        import os as _os

        content: List[Dict[str, Any]] = []
        if image_path and _os.path.exists(image_path):
            content.append({"type": "image", "image": image_path})

        prompt_text = (
            f"Claim: {claim}\n\n"
            "Determine the truthfulness of this claim.\n"
            "Use tools to gather evidence. If evidence is insufficient, reply with\n"
            "needs_more_info and 1-2 precise search queries (at most once).\n"
            "After one follow-up retrieval, you must submit a final verdict.\n"
            "When you are confident, respond with ONLY a submit_verdict tool_call."
        )
        content.append({"type": "text", "text": prompt_text})
        return content

    def _inject_forced_search(
        self,
        claim: str,
        messages: List[Dict[str, Any]],
        accumulated_evidence: List[Dict[str, Any]],
    ) -> None:
        """Run one search using the querygen model BEFORE the first model turn.

        Adds a simulated assistant tool_call turn + the real tool result turn
        to ``messages`` in-place, and populates ``accumulated_evidence`` with
        the hits found.  The model's first turn will therefore already have
        web evidence in its context.

        Query selection priority (QueryGenModelExpander):
          1. ``question``   鈥?the full question form generated by the model
          2. first keyword  鈥?first pipe-separated keyword phrase
          3. claim excerpt  鈥?first 80 chars of the claim (safe fallback)
        """
        expander = self.executor.query_engine.expander
        try:
            query = expander.best_query(claim)
        except Exception as exc:
            logger.warning("force_initial_search: best_query failed (%s), using claim excerpt", exc)
            query = claim[:80]

        if not query:
            query = claim[:80]

        if self.verbose:
            print(f"\n[Force Initial Search] query={query!r}")

        # Simulate the assistant deciding to search
        fake_assistant = (
            "I will search the web for evidence before analysing this claim.\n\n"
            "```tool_call\n"
            f'{{"name": "web_search", "arguments": {{"query": {json.dumps(query)}}}}}\n'
            "```"
        )
        messages.append({"role": "assistant", "content": fake_assistant})

        # Execute the search for real
        result = self.executor.execute("web_search", {"query": query})

        # Collect hits into accumulated_evidence so they appear in every
        # subsequent evidence-context block
        if result.success and isinstance(result.data, list):
            for hit in result.data:
                if isinstance(hit, dict) and hit.get("url"):
                    accumulated_evidence.append(hit)

        # Rescue: if QueryEngine returned 0, try a direct simple search
        if not accumulated_evidence:
            logger.warning(
                "force_initial_search: 0 results from QueryEngine path, "
                "trying direct search bypass"
            )
            try:
                direct_results = self.executor.search_client.search(
                    query, num_results=5
                )
                logger.info(
                    "force_initial_search: direct bypass returned %d results",
                    len(direct_results)
                )
                for r in direct_results:
                    accumulated_evidence.append({
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet,
                        "source_engine": r.source,
                    })
            except Exception as exc:
                logger.error("force_initial_search: direct bypass also failed: %s", exc)

        # Format and inject as a tool-result turn
        tool_msg = self._format_tool_result(
            result,
            claim=claim,
            accumulated_evidence=accumulated_evidence,
            top_k_context=self.top_k_context,
            max_context_length=self.max_context_length,
        )
        tool_feedback = {"role": self._tool_feedback_role(), "content": tool_msg}
        if tool_feedback["role"] == "tool":
            tool_feedback["name"] = "web_search"
        messages.append(tool_feedback)

        if self.verbose:
            print(
                f"[Force Initial Search] done?"
                f"evidence pool: {len(accumulated_evidence)} items"
            )

    def _collect_evidence_only(
        self,
        claim: str,
        accumulated_evidence: List[Dict[str, Any]],
    ) -> None:
        """Run the forced initial search but do NOT inject any turns into messages.

        Used by ``react_rag`` mode: evidence is folded into the initial user
        message instead of appended as separate assistant/tool turns, keeping
        the conversation history clean and matching the training data structure.
        """
        expander = self.executor.query_engine.expander
        try:
            query = expander.best_query(claim)
        except Exception as exc:
            logger.warning("_collect_evidence_only: best_query failed (%s), using claim excerpt", exc)
            query = claim[:80]

        if not query:
            query = claim[:80]

        if self.verbose:
            print(f"\n[Collect Evidence] query={query!r}")

        result = self.executor.execute("web_search", {"query": query})
        if result.success and isinstance(result.data, list):
            for hit in result.data:
                if isinstance(hit, dict) and hit.get("url"):
                    accumulated_evidence.append(hit)

        # Rescue: if QueryEngine returned 0, try a direct simple search
        if not accumulated_evidence:
            logger.warning(
                "_collect_evidence_only: 0 results from QueryEngine path, "
                "trying direct search bypass"
            )
            try:
                direct_results = self.executor.search_client.search(
                    query, num_results=5
                )
                logger.info(
                    "_collect_evidence_only: direct bypass returned %d results",
                    len(direct_results)
                )
                for r in direct_results:
                    accumulated_evidence.append({
                        "title": r.title,
                        "url": r.url,
                        "snippet": r.snippet,
                        "source_engine": r.source,
                    })
            except Exception as exc:
                logger.error("_collect_evidence_only: direct bypass also failed: %s", exc)

        if self.verbose:
            print(f"[Collect Evidence] done {len(accumulated_evidence)} items collected")

    def _build_rag_user_content(
        self,
        claim: str,
        image_path: Optional[str],
        accumulated_evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build the initial user message in RAG-format matching training data.

        Format mirrors test_qwen_rag.json exactly::

            [image]
            You are a fact-checking assistant. Use the following retrieved
            evidence to help verify the claim.

            === Retrieved Evidence ===
            [Source 1] (web, relevance: 0.91)
            Title: ...
            Content: ...
            URL: ...

            === Claim to Verify ===
            Claim: {claim}

            Based on the evidence above and the image (if provided), determine
            the truthfulness of this claim and explain briefly.

            [Tool reminder 鈥?visible to model so it can act on results]
        """
        import os as _os
        content: List[Any] = []

        if image_path and _os.path.exists(image_path):
            content.append({"type": "image", "image": image_path})

        if accumulated_evidence:
            top_ev = accumulated_evidence[:self.top_k_context]
            evidence_parts = []
            for i, src in enumerate(top_ev, 1):
                source_type = src.get("source_type", "web")
                title = src.get("title", "Untitled")
                text = src.get("snippet", src.get("text", ""))
                if len(text) > 500:
                    text = text[:500]
                score = src.get("bm25_score", src.get("final_score", 0.95))
                url = src.get("url", "")
                evidence_parts.append(
                    f"[Source {i}] ({source_type}, relevance: {score:.2f})\n"
                    f"Title: {title}\n"
                    f"Content: {text}\n"
                    f"URL: {url}"
                )
            evidence_block = "\n\n".join(evidence_parts)
            prompt_text = (
                "You are a fact-checking assistant. Use the following retrieved "
                "evidence to help verify the claim.\n\n"
                "=== Retrieved Evidence ===\n"
                f"{evidence_block}\n\n"
                "=== Claim to Verify ===\n"
                f"Claim: {claim}\n\n"
                "=== Instructions ===\n"
                "Analyse the evidence above (and the image if provided) carefully.\n\n"
                "**Case A Evidence is sufficient:**\n"
                "Begin your answer with exactly one label: True, False, or Mixture.\n"
                "Then provide a brief explanation citing concrete numbers, dates, "
                "or quotes from the evidence.\n\n"
                "**Case B Evidence is NOT sufficient:**\n"
                "Begin your answer with: needs_more_info\n"
                "Then explain exactly what critical data, time period, or statistical "
                "metric is missing to verify this claim.\n"
                "Finally, provide 1-2 precise search queries that would fill the gap, "
                "formatted as:\n"
                "Search Queries:\n"
                "1. <query>\n"
                "2. <query>\n\n"
                "Important: Use needs_more_info at most once. After one follow-up "
                "retrieval, you must output a final label (True/False/Mixture/"
                "Unverifiable) with concise evidence."
            )
        else:
            prompt_text = (
                f"Claim: {claim}\n"
                "No prior evidence was retrieved. Search the web for evidence "
                "and then submit your verdict."
            )

        content.append({"type": "text", "text": prompt_text})
        return content


    def _run_direct(
        self,
        claim: str,
        image_path: Optional[str],
        episode: AgentEpisode,
        accumulated_evidence: List[Dict[str, Any]],
    ) -> AgentEpisode:
        """
        Direct verdict mode: evidence 鈫?single RAG-format inference 鈫?verdict.

        Mirrors the inference_results pipeline (inference.py) exactly:
        collected evidence is formatted as [Source N] blocks and fed with the
        exact same prompt template the LoRA adapter was trained on
        (see Qwen2-VL/data_qwen/test_qwen_rag.json).

        Bypasses the ReAct tool-calling loop entirely so the LoRA weights
        are used in-distribution.

        If the model returns ``needs_more_info`` with search queries, those
        queries are executed automatically, and evidence is re-evaluated
        (up to 2 retry rounds).
        """
        max_retries = 1
        for attempt in range(1 + max_retries):
            result = self._generate_verdict_direct(claim, image_path, accumulated_evidence)

            # Check for needs_more_info with embedded search queries
            nmi_queries = self._parse_needs_more_info(result["justification"])
            if nmi_queries and attempt < max_retries and self.executor.search_count < self.max_searches:
                if self.verbose:
                    print(f"[direct needs_more_info #{attempt+1}] Auto-searching: {nmi_queries}")
                for nq in nmi_queries:
                    if self.executor.search_count >= self.max_searches:
                        break
                    sr = self.executor.execute("web_search", {"query": nq})
                    if sr.success and isinstance(sr.data, list):
                        for hit in sr.data:
                            if isinstance(hit, dict) and hit.get("url"):
                                accumulated_evidence.append(hit)
                continue  # retry with richer evidence

            # Got a real verdict (or exhausted retries)
            break

        episode.verdict = result["verdict"]
        episode.justification = result["justification"]
        episode.confidence = result.get("confidence", 0.7)
        episode.finished = True
        episode.num_searches = self.executor.search_count
        episode.turns.append(
            AgentTurn(role="assistant", content=result["justification"])
        )
        if self.verbose:
            print(f"\n=== VERDICT (direct): {episode.verdict} ===")
            print(f"Justification: {episode.justification[:300]}")
        return episode

    def _generate_verdict_direct(
        self,
        claim: str,
        image_path: Optional[str],
        accumulated_evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Build the RAG-format single-turn prompt and call the model.

        Prompt format matches Qwen2-VL/data_qwen/test_qwen_rag.json:

            You are a fact-checking assistant. Use the following retrieved
            evidence to help verify the claim.

            === Retrieved Evidence ===
            [Source 1] (web, relevance: 0.91)
            Title: ...
            Content: ...
            URL: ...

            === Claim to Verify ===
            Claim: {claim}

            Based on the evidence above and the image (if provided), determine
            the truthfulness of this claim and explain briefly.
        """
        import os as _os

        content: List[Any] = []

        # Image (keep consistent with training data which includes images)
        if image_path and _os.path.exists(image_path):
            content.append({"type": "image", "image": image_path})

        # Evidence block
        if accumulated_evidence:
            top_ev = accumulated_evidence[:self.top_k_context]
            evidence_parts = []
            for i, src in enumerate(top_ev, 1):
                source_type = src.get("source_type", "web")
                title = src.get("title", "Untitled")
                text = src.get("snippet", src.get("text", ""))
                # Truncate long snippets
                if len(text) > 500:
                    text = text[:500]
                score = src.get("bm25_score", src.get("final_score", 0.95))
                url = src.get("url", "")
                evidence_parts.append(
                    f"[Source {i}] ({source_type}, relevance: {score:.2f})\n"
                    f"Title: {title}\n"
                    f"Content: {text}\n"
                    f"URL: {url}"
                )
            evidence_block = "\n\n".join(evidence_parts)
            prompt_text = (
                "You are a fact-checking assistant. Use the following retrieved "
                "evidence to help verify the claim.\n\n"
                "=== Retrieved Evidence ===\n"
                f"{evidence_block}\n\n"
                "=== Claim to Verify ===\n"
                f"Claim: {claim}\n\n"
                "=== Instructions ===\n"
                "Analyse the evidence above (and the image if provided) carefully.\n\n"
                "**Case A Evidence is sufficient:**\n"
                "Begin your answer with exactly one label: True, False, or Mixture.\n"
                "Then provide a brief explanation citing concrete numbers, dates, "
                "or quotes from the evidence.\n\n"
                "**Case B Evidence is NOT sufficient:**\n"
                "Begin your answer with: needs_more_info\n"
                "Then explain exactly what critical data, time period, or statistical "
                "metric is missing to verify this claim.\n"
                "Finally, provide 1-2 precise search queries that would fill the gap, "
                "formatted as:\n"
                "Search Queries:\n"
                "1. <query>\n"
                "2. <query>\n\n"
                "Important: Use needs_more_info at most once. After one follow-up "
                "retrieval, you must output a final label (True/False/Mixture/"
                "Unverifiable) with concise evidence."
            )
        else:
            # No evidence available fall back to image-only prompt
            prompt_text = (
                f"Claim: {claim}\n"
                "Determine the truthfulness and explain briefly.\n\n"
                "Rules (strict):\n"
                "1) Choose exactly ONE label from: True, False, Unknown.\n"
                "2) Evidence requirement: To judge True/False, you must quote "
                "specific numbers or text visible in the image. If you cannot "
                "find the exact evidence, default to Unknown.\n"
            )

        content.append({"type": "text", "text": prompt_text})
        messages = [{"role": "user", "content": content}]

        raw = self.client.chat(messages)
        if self.verbose:
            print(f"[Direct Verdict raw]\n{raw[:600]}")
        return self._parse_direct_verdict(raw)

    def _tool_feedback_role(self) -> str:
        return self.policy.tool_feedback_role()

    def _allow_text_fallback(self, turn_idx: int, consecutive_no_tool: int) -> bool:
        return self.policy.allow_text_fallback(
            turn_idx=turn_idx,
            consecutive_no_tool=consecutive_no_tool,
        )

    def _ensure_minimum_fetch(
        self,
        claim: str,
        messages: List[Dict[str, Any]],
        episode: AgentEpisode,
        accumulated_evidence: List[Dict[str, Any]],
    ) -> bool:
        return ensure_minimum_fetch(
            executor=self.executor,
            claim=claim,
            messages=messages,
            episode=episode,
            accumulated_evidence=accumulated_evidence,
            format_tool_result=self._format_tool_result,
            top_k_context=self.top_k_context,
            max_context_length=self.max_context_length,
            tool_feedback_role=self._tool_feedback_role(),
            agent_turn_cls=AgentTurn,
        )

    @staticmethod
    def _parse_direct_verdict(text: str) -> Dict[str, Any]:
        parser = AgentOutputParser(tool_names=FactCheckAgent._TOOL_NAMES)
        return parser.parse_direct_verdict(text)

    @staticmethod
    def _parse_needs_more_info(text: str) -> Optional[List[str]]:
        parser = AgentOutputParser(tool_names=FactCheckAgent._TOOL_NAMES)
        return parser.parse_needs_more_info(text)

    @staticmethod
    def _looks_like_submit_verdict_attempt(text: str) -> bool:
        return AgentOutputParser.looks_like_submit_verdict_attempt(text)

    def _parse_tool_call(self, text: str) -> Optional[Dict[str, Any]]:
        parsed = self.output_parser.parse_tool_call(text)
        if parsed is None:
            preview = text[:200] if isinstance(text, str) else ""
            lower = text.lower() if isinstance(text, str) else ""
            if re.search(r"\bneeds[_\s-]*more[_\s-]*info\b", lower, re.IGNORECASE):
                logger.info("No tool_call parsed (needs_more_info text mode): %s", preview)
            elif self._extract_plain_verdict(text):
                logger.info("No tool_call parsed (plain-text verdict mode): %s", preview)
            else:
                logger.warning("Failed to parse tool_call: %s", preview)
        return parsed

    def _strip_post_tool_hallucination(self, text: str) -> str:
        return self.output_parser.strip_post_tool_hallucination(text)

    def _extract_plain_verdict(self, text: str) -> Optional[Dict[str, Any]]:
        return self.output_parser.extract_plain_verdict(text)

    @staticmethod
    def _build_evidence_context(
        evidence: List[Dict[str, Any]],
        claim: str,
        top_k: int = 5,
        max_length: int = 2000,
    ) -> str:
        """
        Format accumulated search results as a structured evidence block,
        following the RetrievedContext.format_context() style from
        src/reasoning/inference.py.

        Deduplicates by URL and takes the top_k items.
        Returns an empty string when evidence is empty.
        """
        if not evidence:
            return ""

        # Deduplicate by URL, preserving insertion order
        seen_urls: dict = {}
        for item in evidence:
            url = item.get("url", "")
            if url and url not in seen_urls:
                seen_urls[url] = item
        deduped = list(seen_urls.values())[:top_k]

        # Normalise score field: RetrievedContext.format_context() reads
        # 'final_score'; AgentQueryEngine returns 'bm25_score'.
        # Build normalised copies so the source dicts are not mutated.
        normalised = []
        for src in deduped:
            s = dict(src)
            if "final_score" not in s:
                s["final_score"] = s.get("bm25_score", s.get("credibility_score", 0.0))
            normalised.append(s)

        ctx = RetrievedContext(claim=claim, sources=normalised, top_k=top_k)
        # Respect max_context_length
        formatted = ctx.format_context()
        if len(formatted) > max_length:
            formatted = formatted[:max_length] + "\n... [evidence truncated]"

        return (
            "=== Retrieved Evidence (use this to inform your verdict) ===\n"
            + formatted +
            "\n=== End of Evidence ==="
        )

    @staticmethod
    def _format_tool_result(
        result: ToolResult,
        claim: str = "",
        accumulated_evidence: Optional[List[Dict[str, Any]]] = None,
        top_k_context: int = 5,
        max_context_length: int = 2000,
    ) -> str:
        """
        Format a ToolResult into a user-role message for the model.

        For web_search results, instead of raw JSON we return a structured
        evidence block (RetrievedContext style) so the model can easily
        read and cite the sources.  Other tools still return JSON payloads.
        """
        if not result.success:
            return (
                f"[Tool Error {result.tool_name}]\n"
                f"{result.error}"
            )

        # web_search: render as structured evidence block
        if result.tool_name == "web_search" and isinstance(result.data, list):
            evidence_block = FactCheckAgent._build_evidence_context(
                result.data, claim, top_k=top_k_context, max_length=max_context_length
            )
            if evidence_block:
                return (
                    f"[Tool Result web_search]\n"
                    f"{evidence_block}\n\n"
                    "Review the evidence above. If you have enough information, "
                    "call submit_verdict. Otherwise, use fetch_page_content on "
                    "the most relevant URL, or run another search."
                )
            # Fallback for empty list
            return (
                "[Tool Result web_search]\n"
                "No results found. Try a different query, or submit your best verdict."
            )

        # All other tools: standard JSON payload
        payload = json.dumps(result.data, ensure_ascii=False, indent=2)
        return (
            f"[Tool Result {result.tool_name}]\n"
            f"{payload}"
        )

