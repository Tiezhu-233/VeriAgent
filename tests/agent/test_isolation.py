from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

from src.data.records import ClaimInput
from src.retrieval.service import RetrievalService
from src.services.checks import Dependencies, run_check
from src.utils.config_loader import load_settings


def test_interleaved():
    cfg = load_settings()
    cancel = Event()
    barrier = Barrier(2)

    class Model:
        def chat(self, messages):
            assert "alpha" not in str(messages)
            assert "beta" in str(messages)
            return '{"verdict":"Unknown","justification":"No sources","missing_facts":["source"]}'

    def engine(q, n, t):
        barrier.wait(timeout=3)
        if q == "alpha":
            cancel.set()
        return []

    deps = Dependencies(cfg, Model(), RetrievalService(cfg, search_client=engine))
    with ThreadPoolExecutor(max_workers=2) as pool:
        a = pool.submit(run_check, ClaimInput("a", "alpha"), deps, cancelled=cancel.is_set)
        b = pool.submit(run_check, ClaimInput("b", "beta"), deps)
    a, b = a.result(), b.result()
    assert a.status == "cancelled" and a.usage["model_calls"] == 0
    assert b.verdict == "Unverifiable" and b.usage["model_calls"] == 1
    assert a.run_id != b.run_id and a.events is not b.events
