import json

import pytest

from src.utils.config_loader import load_settings, preflight, redact


def test_config(monkeypatch, tmp_path):
    p = tmp_path / "x.yaml"
    for bad in ("unknown: 1", "budget: {max_model_calls: -1}", "agent: {foo: true}"):
        p.write_text(bad)
        with pytest.raises(ValueError):
            load_settings(p)
    c = load_settings(overrides={"model": {"base_model_path": str(tmp_path / "bad")}})
    with pytest.raises(ValueError, match="model missing"):
        preflight(c)
    monkeypatch.setenv("TAVILY_API_KEY", "test: secret")
    cfg = load_settings("config/agent_config.yaml", {"agent": {"max_turns": 2}})
    assert cfg["search"]["tavily"]["api_key"] == "test: secret"
    assert "test: secret" not in json.dumps(redact(cfg))
    assert cfg["agent"]["max_turns"] == 2
    preflight(load_settings("config/profiles/replay.yaml"))
    assert redact("task-123") == "task-123"
    assert "abc" not in redact("Bearer abc")
    assert load_settings("config/retrieval_config.yaml")["budget"]["max_fetch_attempts"] == 20
