"""Common retrieval boundary for ReAct and batch RAG."""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from src.agent.budget import Stop
from src.agent.evidence import canonical_url, normalize
from src.agent.policy import can_retry
from src.data.loaders import iter_objects

from .fetcher import ContentFetcher
from .search_api import SearchClient
from .sources import rejection


@dataclass
class RetrievalBatch:
    candidates: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    passages: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    status: str = "empty"


def attempt(state, kind, tool, call, *, cached=False, parent=None):
    budget = state.budget
    for n in range(budget.config["retries"] + 1):
        budget.reserve("cache_hits" if cached else kind)
        start = time.perf_counter()
        try:
            value = call(budget.remaining())
            budget.check()
        except TimeoutError:
            code = "provider_timeout"
        except Stop as exc:
            code = str(exc)
        except Exception:
            code = "provider_error"
        else:
            state.events.emit(
                kind,
                tool,
                "ok" if value else "empty",
                start=start,
                parent_id=parent,
                attempt=n + 1,
                cache_hit=cached,
            )
            return value
        state.events.emit(
            kind,
            tool,
            "error",
            code,
            start=start,
            parent_id=parent,
            attempt=n + 1,
            cache_hit=cached,
        )
        if cached or not can_retry(code, state) or n == budget.config["retries"]:
            raise Stop(code)
        budget.backoff(n)


def _dict(value):
    return value if isinstance(value, dict) else vars(value)


def search_engines(state, engines, query, n, batch=None, cached=False, parent=None):
    batch = batch or RetrievalBatch()
    cfg = state.cfg["search"]

    def run(item):
        name, engine = item
        try:
            rows = attempt(
                state,
                "search_attempts",
                name,
                lambda t: engine(query, n, t),
                cached=cached,
                parent=parent,
            )
            return rows, ""
        except Stop as exc:
            if str(exc) in (
                "cancel_requested",
                "budget_exhausted",
                "deadline_exceeded",
                "replay_miss",
            ):
                raise
            return [], str(exc)

    found = {}

    def collect(result):
        rows, error = result
        if error:
            state.last_error = error
            batch.errors.append(error)
            return
        state.successful_checks += 1
        for row in map(_dict, rows):
            why = rejection(
                state.cfg["retrieval"],
                row.get("url", ""),
                state.case.as_of,
                row.get("published_at"),
            )
            if why:
                batch.rejected.append(why)
            else:
                found.setdefault(canonical_url(row["url"]), row)

    if cfg["mode"] == "parallel":
        with ThreadPoolExecutor(max_workers=state.cfg["fetch"]["max_workers"]) as pool:
            for result in pool.map(run, engines.items()):
                collect(result)
    else:
        for engine in engines.items():
            collect(run(engine))
            if len(found) >= cfg["min_results"]:
                break
    return list(found.values())[:n]


def _terms(s):
    return set(re.findall(r"\w+", s.casefold()))


def ingest(state, doc, subclaim_id="main", query=""):
    """Choose a complete relevant excerpt and preserve its offset in the full snapshot."""
    url = doc.get("url", doc.get("canonical_url", ""))
    text = doc.get("content") or doc.get("text") or doc.get("excerpt") or ""
    kind = doc.get("kind", "passage")
    if doc.get("snippet_only") or kind == "snippet":
        return None
    if not text.strip():
        raise Stop("empty_body")
    published = doc.get("published_at")
    why = rejection(state.cfg["retrieval"], url, state.case.as_of, published, text)
    if why:
        raise Stop(why)
    body = normalize(text)
    terms = _terms(query or state.case.text)
    spans = [normalize(p) for p in re.split(r"\n+|(?<=[.!?。])\s+", text) if p.strip()]
    selected = max(spans, key=lambda p: len(_terms(p) & terms))
    start = body.index(selected)
    if len(body) <= 800:
        selected, start = body, 0
    elif len(selected) > 800:
        words = selected.split()
        windows = [" ".join(words[i : i + 70]) for i in range(0, len(words), 70)]
        selected = max(windows, key=lambda p: len(_terms(p) & terms))
        start = body.index(selected, start)
    metadata = {
        k: doc[k]
        for k in ("date_source", "reference_id", "match_score", "region", "given")
        if k in doc
    }
    metadata["paragraph"] = (
        text[: text.find(selected)].count("\n") + 1 if selected in text else None
    )
    return state.store.add_passage(
        url,
        selected,
        kind=kind,
        snapshot=body,
        start=start,
        subclaim_id=subclaim_id,
        stance=doc.get("stance", "unknown"),
        published_at=published,
        origin_group=doc.get("origin_group"),
        step=len(state.events.items),
        metadata=metadata,
    )


class RetrievalService:
    def __init__(self, cfg, replay=None, search_client=None, fetcher=None):
        self.cfg = cfg
        self.backend = cfg["retrieval"]["backend"]
        self.replay = replay
        self.search_client = search_client or SearchClient(cfg["search"])
        self.fetcher = fetcher or ContentFetcher(cfg["fetch"])
        if self.backend == "corpus":
            self.corpus = {}
            for _, row in iter_objects(cfg["retrieval"]["corpus"]):
                url = canonical_url(row["url"])
                if url in self.corpus:
                    raise ValueError("duplicate canonical corpus URL")
                if not row.get("text") or {
                    "label",
                    "ground_truth",
                    "reference_text",
                    "answer",
                }.intersection(row):
                    raise ValueError("invalid independent corpus")
                self.corpus[url] = row
            if not self.corpus:
                raise ValueError("empty corpus")

    def engines(self, state):
        if self.backend == "replay":
            return {
                "replay": lambda q, n, t: self.replay.response(state.case.claim_id, "search", q)[:n]
            }
        if self.backend == "corpus":

            def lookup(q, n, t):
                keys = _terms(q)
                ranked = sorted(
                    self.corpus.values(), key=lambda r: len(keys & _terms(r["text"])), reverse=True
                )
                return [
                    {
                        "url": r["url"],
                        "title": r.get("title", ""),
                        "snippet": r["text"][:220],
                        "published_at": r.get("published_at"),
                    }
                    for r in ranked
                    if keys & _terms(r["text"])
                    and not rejection(
                        self.cfg["retrieval"],
                        r["url"],
                        state.case.as_of,
                        r.get("published_at"),
                        r["text"],
                    )
                ][:n]

            return {"corpus": lookup}
        if self.backend == "given":
            raise Stop("action_blocked")
        if callable(self.search_client):
            return {"custom": self.search_client}
        if hasattr(self.search_client, "engines"):
            return self.search_client.engines()
        return {"custom": lambda q, n, t: self.search_client.search(q, n)}

    def fetch(self, state, source_id, subclaim_id="main", query="", parent=None):
        if source_id not in state.store.sources or source_id in state.attempts:
            raise Stop("invalid_source")
        state.attempts.add(source_id)
        url = state.store.sources[source_id]

        def call(timeout):
            if self.backend == "replay":
                return self.replay.response(state.case.claim_id, "fetch", url)
            if self.backend == "corpus":
                return self.corpus[url]
            if self.backend != "online":
                raise Stop("action_blocked")
            if hasattr(self.fetcher, "get"):

                def redirect():
                    state.budget.reserve("fetch_attempts")
                    state.events.emit("fetch_attempts", "redirect", parent_id=parent)

                return self.fetcher.get(
                    url, timeout, lambda v: not rejection(self.cfg["retrieval"], v), redirect
                )
            return self.fetcher.fetch_url(url)

        doc = _dict(
            attempt(
                state,
                "fetch_attempts",
                self.backend,
                call,
                cached=self.backend != "online",
                parent=parent,
            )
        )
        if not doc.get("success", True):
            raise Stop("unreadable_page")
        e = ingest(state, {"url": url, **doc}, subclaim_id, query)
        if not e:
            raise Stop("empty_body")
        state.events.emit(
            "passage", "fetch_page_content", evidence_ids=[e.evidence_id], parent_id=parent
        )
        return e

    def retrieve(self, query_plan, state, policy=None, num_results=5):
        policy = policy or self.cfg["retrieval"]
        batch = RetrievalBatch()
        fresh = []
        for q in query_plan.queries:
            key = normalize(q).casefold()
            if key not in state.queries and key not in {normalize(x).casefold() for x in fresh}:
                fresh.append(q)
        if not fresh:
            raise Stop("repeat_query")
        state.budget.reserve("search_actions")
        parent = state.events.emit(
            "search", "web_search", source=query_plan.source, subclaim_id=query_plan.subclaim_id
        )
        groups = state.store.group_sources()
        for i, q in enumerate(fresh):
            if i:
                state.budget.reserve("expanded_queries")
            state.queries.add(normalize(q).casefold())
            found = search_engines(
                state, self.engines(state), q, num_results, batch, self.backend != "online", parent
            )
            hits = state.store.add_hits(found, subclaim_id=query_plan.subclaim_id, step=parent)
            batch.candidates.extend(hits)
        state.budget.used["new_sources"] += len(state.store.group_sources() - groups)
        if policy["auto_fetch"]:
            from src.agent.loop import choose_next_source

            for _ in range(min(self.cfg["run"]["max_fetch_candidates"], policy["fetch_per_round"])):
                sid = choose_next_source(state)
                if not sid or (
                    self.backend == "online" and not state.budget.left()["fetch_attempts"]
                ):
                    break
                try:
                    batch.passages.append(
                        self.fetch(state, sid, query_plan.subclaim_id, fresh[0], parent)
                    )
                except Stop as exc:
                    if str(exc) in (
                        "replay_miss",
                        "cancel_requested",
                        "deadline_exceeded",
                        "budget_exhausted",
                    ):
                        raise
                    batch.errors.append(str(exc))
                    state.last_error = str(exc)
        if (
            batch.candidates
            and not batch.passages
            and batch.errors
            and all(
                err in ("provider_timeout", "temporary_error", "provider_error")
                for err in batch.errors
            )
        ):
            if not any(e.kind == "passage" for e in state.store.items.values()):
                raise Stop(batch.errors[-1])
        batch.usage = dict(state.budget.used)
        if batch.errors:
            batch.status = "partial" if batch.candidates else "error"
        elif batch.candidates:
            batch.status = "success"
        state.events.emit(
            "retrieval",
            "web_search",
            batch.status,
            evidence_ids=[e.evidence_id for e in batch.passages],
            parent_id=parent,
            rejected=batch.rejected,
            errors=batch.errors,
        )
        return batch
