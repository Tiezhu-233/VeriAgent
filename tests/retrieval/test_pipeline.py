import asyncio
import json

import pytest

from src.retrieval.pipeline import RetrievalPipeline
from src.utils.config_loader import load_settings


def test_concurrent_batch(tmp_path):
    p = RetrievalPipeline(load_settings("config/profiles/replay.yaml"))
    rows = p.load_predictions("tests/fixtures/cases.jsonl")
    target = tmp_path / "retrieved.jsonl"
    results = asyncio.run(p.process_batch_async(rows, target))
    assert [r.id for r in results] == ["archive", "missing"]
    assert results[0].reranked_documents[0]["snapshot_id"]
    assert results[1].status == "empty"
    assert p.process_batch(rows, target) == []
    with pytest.raises(ValueError):
        p.process_batch([{"id": "", "claim": "no id"}], target)
    assert len(list(map(json.loads, target.read_text().splitlines()))) == 2
