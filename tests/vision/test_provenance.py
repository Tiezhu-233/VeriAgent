from dataclasses import replace

from PIL import Image

from src.data.loaders import load_records
from src.services.checks import build_dependencies, run_check
from src.utils.config_loader import load_settings
from src.vision.lookup import Gallery


def test_old_image(tmp_path):
    cfg = load_settings("config/profiles/vision.yaml")
    deps = build_dependencies(cfg)
    case = load_records("tests/fixtures/vision.jsonl", image_policy="required")[0].claim
    ep = run_check(case, deps)
    assert ep.verdict == "False" and ep.citations[0]["published_at"] == "2023-04-02"
    assert not ep.image_used
    assert run_check(replace(case, image_refs=()), deps).stop_reason == "image_missing"
    g = Gallery(cfg["vision"]["gallery"])
    source = case.image_refs[0]
    assert g.lookup(source)[0]["confirmed"]
    with Image.open(source) as img:
        for i, derived in enumerate(
            (img.resize((48, 48)), img.crop((3, 2, 85, 83)), Image.new("RGB", (96, 96), "green"))
        ):
            path = tmp_path / f"im{i}.png"
            derived.save(path)
            assert not any(m["confirmed"] for m in g.lookup(path))
    deps.vision = lambda *args: (_ for _ in ()).throw(TimeoutError())
    assert run_check(case, deps).stop_reason == "provider_timeout"


def test_unconfirmed_image_cannot_support_the_historical_citation(tmp_path):
    cfg = load_settings("config/profiles/vision.yaml")
    deps = build_dependencies(cfg)
    case = load_records("tests/fixtures/vision.jsonl")[0].claim
    changed = tmp_path / "similar.png"
    with Image.open(case.image_refs[0]) as im:
        im.convert("RGB").resize((90, 90)).save(changed)
    candidates = deps.vision.gallery.lookup(changed)
    assert candidates and not candidates[0]["confirmed"]
    # The model repeats the same historical citation, but the picture is unverified.
    deps.replay.data["photo"]["model"] *= 2
    episode = run_check(replace(case, image_refs=(str(changed),)), deps)
    assert episode.status == "insufficient_evidence"
    assert episode.verdict == "Unverifiable" and not episode.citations
    assert episode.stop_reason == "invalid_citation"
