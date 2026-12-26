import json

from run_agent_fact_check import parse_args, prepare
from run_inference_with_context import main
from src.agent.model_client import ModelReply
from src.data.loaders import DEFAULT_INPUT
from src.services import checks


def test_selected_ids_and_compare(monkeypatch, tmp_path):
    a, b = [prepare(parse_args(args))[1] for args in ([], ["--test-data", str(DEFAULT_INPUT)])]
    assert len(a) == 138 and [r.claim.claim_id for r in a] == [r.claim.claim_id for r in b]
    calls = []

    class Model:
        def generate(self, r):
            calls.append(r.messages[1]["content"][-1]["text"])
            return ModelReply('{"verdict":"Unverifiable","justification":"none"}', "model")

    monkeypatch.setattr(checks, "create_model", lambda cfg: Model())
    args = [
        "--config",
        "config/profiles/replay.yaml",
        "--test-data",
        str(DEFAULT_INPUT),
        "--given-evidence",
        "--limit",
        "10",
        "--output",
        str(tmp_path / "out.json"),
    ]
    main(args)
    assert len(calls) == 10
    calls.clear()
    main(args + ["--compare"])
    assert len(calls) == 20

    def ids(mode):
        return [
            r["claim_id"] for r in json.loads((tmp_path / f"out_{mode}_context.json").read_text())
        ]

    assert ids("with") == ids("without") == [r.claim.claim_id for r in a[:10]]
