"""Immutable source snapshots, stable spans and call-specific citation visibility."""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.data.manifest import fingerprint
from src.retrieval.reranker import ContentReranker


def canonical_url(url):
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        raise ValueError("invalid_url")
    pairs = [
        (k, v)
        for k, v in parse_qsl(u.query, keep_blank_values=True)
        if not k.lower().startswith(("utm_", "fbclid", "gclid"))
    ]
    return urlunsplit((u.scheme, u.netloc.lower(), u.path or "/", urlencode(pairs), ""))


def normalize(text):
    return " ".join(text.split())


def date_allowed(published, as_of, required=False):
    if not published:
        return not (as_of or required)
    try:
        return (
            date.fromisoformat(published[:10]) <= date.fromisoformat(as_of[:10])
            if as_of
            else bool(date.fromisoformat(published[:10]))
        )
    except (TypeError, ValueError):
        return False


@dataclass
class Evidence:
    evidence_id: str
    source_id: str
    canonical_url: str
    kind: str
    snapshot_id: str
    excerpt: str
    start: int
    end: int
    origin_group: str
    published_at: str | None = None
    subclaim_id: str = "main"
    stance: str = "unknown"
    first_seen_step: int = 0
    retrieved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shown_in_calls: dict = field(default_factory=dict)
    final_score: float | None = None
    relevance_score: float | None = None
    credibility_score: float | None = None
    metadata: dict = field(default_factory=dict)

    def render(self):
        return f"[{self.evidence_id} | {self.source_id} | {self.kind} | {self.subclaim_id} | {self.published_at or '?'}] {self.canonical_url}\n{self.excerpt}"


class EvidenceStore:
    def __init__(self, claim_id, as_of=None, rerank=None):
        self.claim_id = claim_id
        self.as_of = as_of
        self.require_date = False
        self.sources = {}
        self.items = {}
        self.snapshots = {}
        self.read_ids = set()
        self.origins = {}
        self.reranker = ContentReranker(
            {"strategy": "bm25", "filter": {"min_text_length": 1}, **(rerank or {})}
        )

    def add_passage(
        self,
        url,
        text,
        *,
        kind="passage",
        published_at=None,
        origin_group=None,
        subclaim_id="main",
        stance="unknown",
        step=0,
        metadata=None,
        snapshot=None,
        start=0,
    ):
        url = canonical_url(url)
        text = normalize(text)
        body = normalize(snapshot or text)
        if not text or body[start : start + len(text)] != text:
            raise ValueError("invalid_span")
        sid = "s" + fingerprint([self.claim_id, url])[:12]
        snap = fingerprint(body)
        eid = "e" + fingerprint([sid, kind, snap, start, len(text), published_at, subclaim_id])[:16]
        if eid in self.items:
            return self.items[eid]
        self.sources[sid] = url
        self.snapshots[snap] = body
        group = origin_group or self.origins.get(sid) or url
        if kind != "snippet":
            for existing in self.items.values():
                if existing.kind != "snippet" and existing.snapshot_id == snap:
                    group = existing.origin_group
                    break
        self.origins[sid] = group
        for item in self.items.values():
            if item.source_id == sid:
                item.origin_group = group
        e = Evidence(
            eid,
            sid,
            url,
            kind,
            snap,
            text,
            start,
            start + len(text),
            group,
            published_at,
            subclaim_id,
            stance,
            step,
            metadata=metadata or {},
        )
        self.items[eid] = e
        return e

    def add_hits(self, hits, **kwargs):
        return [
            self.add_passage(
                hit["url"],
                hit.get("snippet") or hit.get("title") or hit["url"],
                kind="snippet",
                published_at=hit.get("published_at"),
                origin_group=hit.get("origin_group"),
                **kwargs,
            )
            for hit in hits
        ]

    def group_sources(self):
        return set(self.origins.values())

    def select_for_context(self, query, top_k=5, rerank=True, focus="main"):
        pool = [
            e
            for e in self.items.values()
            if e.kind in ("snippet", "image_observation")
            or date_allowed(e.published_at, self.as_of)
        ]
        docs = [
            {
                "url": e.canonical_url,
                "text": e.excerpt,
                "rank": i,
                "prechecked": e.kind in ("image_provenance", "image_observation"),
            }
            for i, e in enumerate(pool)
        ]
        self.reranker.top_k = len(pool)
        scores = self.reranker.rerank(query, docs, claim=query) if docs else []
        ranked = []
        for doc in scores:
            e = pool[doc.original_rank]
            e.final_score = doc.final_score
            e.relevance_score = doc.relevance_score
            e.credibility_score = doc.credibility_score
            e.metadata.update(doc.metadata)
            ranked.append(e)

        def priority(e):
            return (
                e.kind != "snippet",
                e.stance == "refute" and e.relevance_score > 0,
                e.subclaim_id == focus,
                e.relevance_score > 0,
                e.final_score,
            )

        ranked.sort(
            key=priority if rerank else lambda e: (e.kind != "snippet", -e.first_seen_step),
            reverse=True,
        )
        groups = set()
        selected = []
        for e in ranked:
            if e.origin_group in groups:
                continue
            selected.append(e)
            groups.add(e.origin_group)
            if len(selected) >= top_k:
                break
        return selected

    def mark_shown(self, call_id, items):
        for e in items:
            self.items[e.evidence_id].shown_in_calls[call_id] = (e.start, e.end)
            self.read_ids.add(e.evidence_id)

    def resolve_citation(self, cite, call_id):
        e = self.items.get(cite.evidence_id)
        if (
            not e
            or e.kind not in ("passage", "image_provenance")
            or call_id not in e.shown_in_calls
        ):
            return None
        if (
            not date_allowed(
                e.published_at, self.as_of, self.require_date or e.kind == "image_provenance"
            )
            or cite.subclaim_id != e.subclaim_id
        ):
            return None
        start, end = e.shown_in_calls[call_id]
        body = self.snapshots[e.snapshot_id]
        pos = body.find(cite.quote, start, end)
        if pos < 0:
            return None
        return {
            **cite.model_dump(),
            "snapshot_id": e.snapshot_id,
            "source_id": e.source_id,
            "url": e.canonical_url,
            "start": pos,
            "end": pos + len(cite.quote),
            "published_at": e.published_at,
            "origin_group": e.origin_group,
            "call_id": call_id,
            "kind": e.kind,
        }
