import pytest

from src.agent.parser import ParseError, parse_action
from src.agent.tools import ToolExecutor


@pytest.mark.parametrize(
    "raw",
    [
        "{",
        "[]",
        '{"name":"foo","arguments":{}}',
        '{"name":"web_search","arguments":{"query":" "}}',
        '{"name":"web_search","arguments":{"query":"q","num_results":true}}',
        '{"verdict":"True","confidence":4,"justification":"x"}',
        '{"verdict":"bad","justification":"x"}',
        '{"query":"a"} {"query":"b"}',
    ],
)
def test_invalid(raw):
    assert isinstance(parse_action(raw), ParseError)


def test_tool_safety():
    t = ToolExecutor({})
    for name, args in [
        ("foo", {}),
        ("web_search", {"text": "arbitrary"}),
        ("fetch_page_content", {"url": "https://example.org"}),
        ("submit_verdict", {"verdict": "True", "justification": "reason"}),
    ]:
        assert not t.execute(name, args).success
    assert t.execute("verify_image", {"focus": "date"}).error == "image_missing"
    assert not t.search_count and not t.fetch_count
    a = parse_action(
        '{"verdict":"False","justification":"reason","citations":[{"evidence_id":"e","quote":"words"}],"missing_facts":["date"],"subclaim_id":"s1"}'
    )
    assert a.arguments["citations"][0]["quote"] == "words"
    assert a.arguments["subclaim_id"] == "s1"
