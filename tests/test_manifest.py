import pytest

from scripts.build_manifest import build_manifest
from src.data.manifest import read_manifest


def test_mapped_ids(tmp_path):
    p = tmp_path / "rows"
    p.write_text('{"claim":"x","label":"True"}')
    out = tmp_path / "manifest.json"
    spec = build_manifest(p, out, "val", True)
    assert read_manifest(out)[0].claim.claim_id == spec["id_map"]["1"]
    p.write_text('{"claim":"changed"}')
    with pytest.raises(ValueError, match="fingerprint"):
        read_manifest(out)
