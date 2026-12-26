import pytest

from src.agent.budget import Stop
from src.agent.context import ContextBuilder
from src.agent.state import RunState
from src.data.records import ClaimInput
from src.utils.config_loader import load_settings


def test_critical_context_and_window():
    state = RunState(
        ClaimInput("test", "price", (), "2024-05-01"),
        load_settings(overrides={"agent": {"max_context_length": 220}}),
    )
    for i in range(5):
        state.store.add_passage(
            f"https://a.test/{i}",
            "Background price " + str(i) + "a" * 500,
            published_at="2021-01-01",
        )
    last = state.store.add_passage(
        "https://b.test", "The price fell 20 percent.", published_at="2024-01-01", stance="refute"
    )
    messages, shown, *_ = ContextBuilder().build(state)
    assert shown == [last] and "2024-05-01" in str(messages)
    state.cfg["model"]["context_window"] = 100
    with pytest.raises(Stop, match="context_overflow"):
        ContextBuilder().build(state)
