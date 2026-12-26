import json

import pytest

from src.data.loaders import DEFAULT_INPUT, load_records


def test_qwen_default_and_explicit_ids_match(tmp_path):
    rows = load_records()
    assert len(rows) == 138

    def ids(data):
        return [r.claim.claim_id for r in data]

    path = tmp_path / "equivalent.jsonl"
    path.write_text(
        "\n".join(json.dumps({"claim": r.claim.text, "claim_id": r.claim.claim_id}) for r in rows)
    )
    assert ids(rows) == ids(load_records(DEFAULT_INPUT)) == ids(load_records(path))
    rag = load_records(DEFAULT_INPUT.with_name("test_qwen_rag.json"))
    assert ids(rows) == ids(rag)
    assert rows[0].claim.text == rag[0].claim.text
    assert not rag[0].sources and not hasattr(rows[0].claim, "label")
    assert load_records(DEFAULT_INPUT.with_name("test_qwen_rag.json"), given=True)[0].sources


def test_mixed_records(tmp_path):
    p = tmp_path / "input"
    p.write_text('{"id":"1",\n"claim":"{}}"}\n{"id":"2","claim":"{}}"}')
    assert len(load_records(p)) == 2
    for bad in (
        "",
        '{"claim":"x"}',
        '[{"id":"a","claim":"x"},{"id":"a","claim":"y"}]',
        '{"id":"1","claim":"x"}\nX',
    ):
        p.write_text(bad)
        with pytest.raises(ValueError, match="input"):
            load_records(p)
    p.write_text('{"id":"1","claim":"test","image":"missing.png"}')
    assert not load_records(p)[0].claim.image_refs
    with pytest.raises(ValueError, match="image_missing"):
        load_records(p, image_policy="required")
