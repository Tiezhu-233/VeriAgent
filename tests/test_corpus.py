import json

from src.agent.query_engine import QueryPlan
from src.agent.state import RunState
from src.data.records import ClaimInput
from src.services.checks import build_dependencies
from src.utils.config_loader import load_settings


def test_fixed_corpus_excludes_annotations_and_future(tmp_path):
    path = tmp_path / "corpus.jsonl"
    docs = [
        {
            "url": "https://fullfact.org/original",
            "text": "Archive original",
            "published_at": "2012-01-01",
        },
        {"url": "https://news.example.org/1", "text": "Archive copy", "published_at": "2021-01-01"},
        {
            "url": "https://archive.example.org/a",
            "text": "Archive update",
            "published_at": "2026-01-01",
        },
        {
            "url": "https://archive.example.org/b",
            "text": "Archive document",
            "published_at": "2022-01-01",
        },
    ]
    path.write_text("\n".join(map(json.dumps, docs)))
    cfg = load_settings(
        overrides={
            "retrieval": {
                "backend": "corpus",
                "corpus": str(path),
                "exclude_texts": ["Archive copy"],
            }
        }
    )
    deps = build_dependencies(cfg, model=False)
    state = RunState(ClaimInput("a", "Archive", as_of="2023-01-01"), cfg)
    batch = deps.retrieval.retrieve(QueryPlan(("Archive",), "raw"), state)
    assert len(batch.passages) == 1 and batch.passages[0].excerpt == "Archive document"
    assert not state.budget.used["search_attempts"] and not state.budget.used["fetch_attempts"]
