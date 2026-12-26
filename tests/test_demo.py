import json
from pathlib import Path

from bs4 import BeautifulSoup

from examples.replay import examples
from scripts.run_benchmark import main


def test_page_examples():
    page = BeautifulSoup(Path("docs/index.html").read_text(encoding="utf8"), "html.parser")
    assert len(page.select("#replay")) == 1
    payload = Path("docs/cases/replay.js").read_text(encoding="utf8").partition(" = ")[2]
    demo = json.loads(payload.strip().rstrip(";"))
    for expected, actual in zip(demo, examples(), strict=True):
        for key in ("id", "status", "reason", "verdict", "citations"):
            assert expected[key] == actual[key]
        assert [s["event"] for s in expected["steps"]] == [s["event"] for s in actual["steps"]]


def test_benchmark_replay(tmp_path):
    result = main(["--config", "config/benchmarks/replay.yaml", "--output", str(tmp_path)])
    assert result["protocol"] == "control_flow_only"
    assert result["groups"]["B"]["mean_model_calls"] == 1
    assert result["groups"]["A"]["resolved"] is None
    assert result["groups"]["B"]["mean_search_actions"] == 1
    assert result["groups"]["B"]["mean_search_attempts"] == 0
    assert result["groups"]["B"]["token_usage"]["input_tokens"]["mean"] is None
    assert result["pairs"]["C->D"]["failure_changes"] == {"six": "recovered"}
