import base64
import json
from io import BytesIO, StringIO

from PIL import Image

from src.crawler.spider import normalize_label
from src.data.loaders import iter_objects
from src.processing.extract_core_reasoning_llm import process_file
from src.processing.image_process import build_index, repair
from src.processing.label_normalize import normalize_to_binary


def test_labels_and_suggestion(tmp_path, monkeypatch):
    for raw, expected in [
        ("Partly True", "Mixture"),
        ("No evidence", "Unverifiable"),
        ("Not true", "False"),
        ("Mixture", "Mixture"),
        ("", None),
        ("Misleading", None),
        ("Unsupported", None),
    ]:
        assert normalize_to_binary(normalize_label(raw)) == expected
    f = tmp_path / "source"
    f.write_text(
        json.dumps({"claim_id": "1", "claim": "abc", "label": "Unverifiable", "split": "test"})
    )
    from src.processing import extract_core_reasoning_llm as module

    monkeypatch.setattr(module, "determine_label_llm", lambda *a: "False")
    monkeypatch.setattr(module, "extract_core_reasoning_llm", lambda *a: [])
    process_file(f, tmp_path / "new")
    row = json.loads((tmp_path / "new").read_text())
    assert row["label"] == "Unverifiable" and row["suggested_label"] == "False"


def test_repair_and_quarantine(tmp_path):
    def source(key, color):
        b = BytesIO()
        Image.new("RGB", (8, 8), color).save(b, format="PNG")
        return {
            "claim_id": key,
            "image_data": [
                {"image_src": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}
            ],
        }

    index = build_index([source("a", "red"), source("b", "blue")])
    (tmp_path / "raw_b_0.png").write_bytes(b"broken")
    assert Image.open(repair(index, tmp_path, "b", 0)).getpixel((0, 0)) == (0, 0, 255)
    f = tmp_path / "input"
    f.write_text('{"id":0}\nbroken\n{\n"id":"{}}"\n}\n')
    bad = StringIO()
    assert len(list(iter_objects(f, quarantine=bad))) == 2 and "broken" in bad.getvalue()
