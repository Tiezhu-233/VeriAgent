import socket

import pytest

from src.agent.budget import Stop
from src.agent.contracts import VerdictCandidate
from src.agent.evidence import EvidenceStore
from src.agent.finalize import assess_candidate
from src.retrieval.fetcher import public_address
from src.retrieval.sources import rejection
from src.utils.config_loader import load_settings


def test_five_repeated_snippets():
    s = EvidenceStore("claim")
    hits = s.add_hits(
        [{"url": f"https://a.org?utm_medium={i}", "snippet": "test text"} for i in range(5)]
    )
    assert len(s.group_sources()) == len(s.items) == 1
    s.mark_shown(1, hits)
    c = VerdictCandidate(
        verdict="True",
        justification="answer",
        citations=[{"evidence_id": hits[0].evidence_id, "quote": "test"}],
    )
    assert not assess_candidate(c, s, 1).can_publish
    s.add_passage("https://a.org", "same copy")
    s.add_passage("https://b.test", "same copy")
    assert len(s.group_sources()) == 1
    assert len(s.items) == 3


def test_policy(monkeypatch):
    cfg = load_settings()["retrieval"]
    assert rejection(cfg, "https://www.fullfact.org/article")
    assert rejection(cfg, "https://foo.test", "2023-01-01", "2024-01-01")
    assert rejection(cfg, "https://foo.test", "2023-01-01", body="no published date")
    assert not rejection(cfg, "https://foo.test", "2023-01-01", "2021-01-01")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(0, 0, 0, 0, ("127.0.0.1", 80))])
    with pytest.raises(Stop, match="blocked"):
        public_address("test", 80)
