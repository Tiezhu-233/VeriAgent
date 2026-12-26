"""
AgentQueryEngine - Query expansion + search + reranking for the fact-check agent.
"""

import json
import logging
import re
from dataclasses import dataclass
from threading import Lock
from typing import Any

from src.retrieval.reranker import ContentReranker

logger = logging.getLogger(__name__)

_STOP = {
    "the",
    "a",
    "an",
    "of",
    "to",
    "in",
    "on",
    "and",
    "or",
    "for",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "with",
    "by",
    "as",
    "at",
    "from",
    "that",
    "this",
    "it",
    "its",
    "their",
    "his",
    "her",
    "they",
    "them",
    "we",
    "you",
    "i",
    "have",
    "has",
    "had",
    "do",
    "did",
    "does",
    "will",
    "would",
    "could",
    "should",
    "may",
    "might",
    "not",
    "no",
    "but",
    "if",
    "so",
    "yet",
    "both",
    "either",
    "than",
    "such",
    "what",
    "which",
    "who",
    "when",
    "where",
    "how",
}

SITE_RE = re.compile(r"site:([^\s|]+)", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z0-9]+", (text or "").lower())
    return [w for w in words if len(w) >= 3 and w not in _STOP]


def _extract_numbers_and_proper(text: str) -> list[str]:
    found: list[str] = []
    found += re.findall(r"\b\d[\d,]*(?:\.\d+)?%?\b", text or "")
    for m in re.finditer(r"\b(?:[A-Z][a-z]+\s+){1,3}[A-Z][a-z]+\b", text or ""):
        found.append(m.group(0))
    return found


def _norm_domain(d: str) -> str:
    d = (d or "").strip().lower()
    if d.startswith("www."):
        d = d[4:]
    return d


def _site_matches(site: str, allow: str) -> bool:
    site = _norm_domain(site)
    allow = _norm_domain(allow)
    return site == allow or site.endswith("." + allow) or allow.endswith("." + site)


class RuleBasedQueryExpander:
    """Generate 2-3 diverse queries from claim + model_query."""

    def expand(self, claim: str, model_query: str) -> list[str]:
        queries: list[str] = []
        mq = (model_query or "").strip()
        if mq:
            queries.append(mq)

        toks = _tokens(claim)
        entities = _extract_numbers_and_proper(claim)
        seen = set(_tokens(mq))
        extra_toks = [t for t in toks if t not in seen][:8]
        extra_ents = [e for e in entities if e.lower() not in seen][:3]
        q2 = " ".join((extra_ents + extra_toks)[:10]).strip()
        if q2 and q2 != mq:
            queries.append(q2)

        q3 = (claim or "").strip()[:80].strip()
        if q3 and q3 not in queries:
            queries.append(q3)

        out: list[str] = []
        seen2 = set()
        for q in queries:
            key = re.sub(r"\s+", " ", q.lower().strip())
            if key and key not in seen2 and len(key) >= 5:
                seen2.add(key)
                out.append(q)
        return out[:3]

    def best_query(self, claim: str) -> str:
        qs = self.expand(claim, "")
        return qs[0] if qs else (claim or "")[:80]


class QueryGenModelExpander:
    """Use fine-tuned Qwen2.5-1.5B query-gen model to produce query JSON."""

    SYSTEM_PROMPT = (
        "You output ONLY a valid JSON object with keys: keywords, question, source_hint. "
        "No extra text. "
        "keywords MUST be exactly two search queries separated by ' | '."
    )

    def __init__(self, model_dir: str, allow_domains: list[str] | None = None):
        self.model_dir = model_dir
        self.allow_domains = [_norm_domain(x) for x in (allow_domains or []) if _norm_domain(x)]
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoTokenizer

        logger.info("Loading query-gen model from %s", self.model_dir)
        tok = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(
            self.model_dir, device_map="auto", torch_dtype=torch.bfloat16
        )
        model.eval()
        self._tokenizer = tok
        self._model = model

    def _fallback_query_json(self, claim: str) -> dict[str, str]:
        base = (claim or "").strip()[:80] or "fact check claim"
        q1 = base
        q2 = " ".join(_tokens(claim)[:8]) or base
        if self.allow_domains and "site:" not in (q1 + " " + q2).lower():
            q2 = f"{q2} site:{self.allow_domains[0]}".strip()
        return {
            "keywords": f"{q1} | {q2}",
            "question": f"What evidence verifies this claim: {base}?",
            "source_hint": self.allow_domains[0] if self.allow_domains else "Unknown",
        }

    def _postprocess_query_json(self, claim: str, out: dict[str, Any]) -> dict[str, str]:
        keywords = str(out.get("keywords", "")).strip()
        question = str(out.get("question", "")).strip()
        source_hint = str(out.get("source_hint", "")).strip()

        parts = [p.strip() for p in keywords.split("|") if p.strip()]
        if len(parts) < 2:
            if parts:
                parts.append(question or (claim or "")[:80])
            else:
                parts = [
                    question or (claim or "")[:80],
                    " ".join(_tokens(claim)[:8]) or (claim or "")[:80],
                ]
        parts = parts[:2]

        if self.allow_domains:
            sites = [_norm_domain(m.group(1)) for m in SITE_RE.finditer(" | ".join(parts))]
            has_allowed = any(any(_site_matches(s, d) for d in self.allow_domains) for s in sites)
            if not has_allowed:
                parts[1] = f"{parts[1]} site:{self.allow_domains[0]}".strip()
            if not source_hint:
                source_hint = self.allow_domains[0]

        if not question:
            question = f"What evidence verifies this claim: {(claim or '')[:80]}?"
        if not source_hint:
            source_hint = "Unknown"

        return {
            "keywords": f"{parts[0]} | {parts[1]}",
            "question": question,
            "source_hint": source_hint,
        }

    def generate(
        self, claim: str, max_new_tokens: int = 256, max_input_tokens: int = 4096
    ) -> dict[str, str] | None:
        self._load()
        domains_block = ""
        if self.allow_domains:
            domains_block = (
                "Allowed domains for site: filters:\n"
                + "\n".join(f"- {d}" for d in self.allow_domains)
                + "\n"
            )

        user_msg = (
            f"Claim: {claim}\n\n"
            f"{domains_block}"
            "Return JSON with keys exactly: keywords, question, source_hint.\n"
            "Requirements:\n"
            "- keywords: exactly two search queries separated by ' | '.\n"
            "- question: one natural-language question.\n"
            "- source_hint: concise source name.\n"
            "- If allowed domains are provided, at least one keyword query must include site:<one_allowed_domain>.\n"
        )

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        try:
            text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            import torch

            inputs = self._tokenizer(text, return_tensors="pt").to(self._model.device)
            if inputs["input_ids"].shape[1] > max_input_tokens:
                from .budget import Stop

                raise Stop("context_overflow")
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )

            gen = self._tokenizer.decode(
                out[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            m = re.search(r"\{.*\}", gen, re.DOTALL)
            if m:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    final_out = self._postprocess_query_json(claim, parsed)
                    return final_out
        except (ValueError, TypeError):
            logger.warning("Invalid QueryGen output")

        return self._fallback_query_json(claim)

    def expand(self, claim: str, model_query: str) -> list[str]:
        """Priority: model_query -> generated keywords -> generated question."""
        return self.combine_queries(claim, model_query, self.generate(claim))

    def combine_queries(self, claim, model_query, result):
        queries: list[str] = []

        # Keep caller-provided query first so needs_more_info follow-up
        # searches are not overwritten by static claim-level query templates.
        if model_query:
            queries.append(model_query)

        if result and isinstance(result, dict):
            kw = result.get("keywords", "")
            parts = [p.strip() for p in kw.split("|") if p.strip()]
            for p in parts:
                if p and p not in queries:
                    queries.append(p)

            question = result.get("question", "").strip()
            if question and question not in queries:
                queries.append(question)

        return queries[:3] if queries else [(claim or "")[:80]]

    def best_query(self, claim: str) -> str:
        result = self.generate(claim)
        if result and isinstance(result, dict):
            question = result.get("question", "").strip()
            if question:
                return question
            parts = [p.strip() for p in result.get("keywords", "").split("|") if p.strip()]
            if parts:
                return parts[0]
        return (claim or "")[:80]


class AgentQueryEngine:
    """Expand -> multi-search -> deduplicate -> rerank."""

    def __init__(self, expander, reranker: ContentReranker):
        self.lock = Lock()
        self.expander = expander
        self.reranker = reranker

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AgentQueryEngine":
        model_dir = config.get("model_dir") or config.get("querygen_model_dir")

        allow_domains = [
            _norm_domain(x) for x in (config.get("allow_domains") or []) if _norm_domain(x)
        ]

        if model_dir:
            expander = QueryGenModelExpander(model_dir, allow_domains=allow_domains)
            logger.info(
                "Using QueryGenModelExpander (model=%s, allow_domains=%s)",
                model_dir,
                allow_domains if allow_domains else "[]",
            )
        else:
            expander = RuleBasedQueryExpander()
            logger.info("Using RuleBasedQueryExpander (no model)")

        from copy import deepcopy

        rerank_cfg = deepcopy(config.get("rerank", {}))
        rerank_cfg.setdefault("strategy", "bm25")
        rerank_cfg.setdefault("top_k", 8)
        rerank_cfg.setdefault("filter", {"min_text_length": 20})
        rerank_cfg["filter"].setdefault("min_text_length", 20)
        reranker = ContentReranker(rerank_cfg)

        return cls(expander=expander, reranker=reranker)


@dataclass(frozen=True)
class QueryPlan:
    queries: tuple[str, ...]
    source: str
    subclaim_id: str = "main"


def plan_queries(state, query, engine=None, gap="", subclaim_id="main"):
    key = (state.case.text, gap, query, subclaim_id, state.cfg["query_engine"]["model_dir"], "v2")
    if key in state.query_cache:
        return state.query_cache[key]
    if engine:
        if isinstance(engine.expander, QueryGenModelExpander):
            with engine.lock:
                state.budget.reserve("querygen_calls")
                import time

                start = time.perf_counter()
                generated = engine.expander.generate(
                    state.case.text,
                    min(256, state.cfg["budget"]["max_output_tokens_per_call"]),
                    state.cfg["budget"]["max_input_tokens_per_call"],
                )
                queries = engine.expander.combine_queries(state.case.text, query, generated)
                state.events.emit("querygen", "expand", start=start)
                state.budget.check()
            source = "querygen"
        else:
            source = "rules"
            queries = engine.expander.expand(state.case.text, query)
    else:
        source = "raw"
        queries = [query]
    plan = QueryPlan(
        tuple(dict.fromkeys(q.strip() for q in [query, *queries] if q.strip())), source, subclaim_id
    )
    state.query_cache[key] = plan
    return plan
