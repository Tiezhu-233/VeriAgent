import re

from src.agent.evidence import date_allowed
from src.retrieval.service import ingest

from .lookup import Gallery
from .ocr import recognize


class VisionTool:
    def __init__(self, cfg):
        self.cfg = cfg
        self.gallery = Gallery(cfg["gallery"]) if cfg["gallery"] else None

    def __call__(self, state, key, focus, timeout):
        path = state.images[key]
        observations = []
        if self.cfg["ocr"]:
            for word in recognize(path, timeout, self.cfg["tesseract_cmd"]):
                observations.append(
                    state.store.add_passage(
                        "https://local.invalid/" + key,
                        word["text"],
                        kind="image_observation",
                        metadata={
                            "region": word["box"],
                            "confidence": word["confidence"],
                            "image_id": key,
                        },
                    )
                )
        if self.gallery:
            matches = self.gallery.lookup(path)
            for match in matches:
                date = match.get("published_at")
                if not (
                    match["confirmed"]
                    and date
                    and match.get("url")
                    and match.get("page_excerpt")
                    and date_allowed(date, state.case.as_of)
                ):
                    continue
                timing = re.search(
                    r"(?:taken|captured|photographed|拍摄于)[^\d]{0,20}((?:19|20)\d\d)",
                    state.case.text,
                    re.I,
                )
                older = timing and date[:4] < timing[1]
                doc = {
                    **match,
                    "kind": "image_provenance",
                    "text": match["page_excerpt"],
                    "date_source": "published_at",
                    "stance": "refute" if older else "unknown",
                }
                e = ingest(state, doc, state.focus)
                e.metadata["image_id"] = key
                observations.append(e)
        state.events.emit(
            "vision",
            "verify_image",
            "observed" if observations else "no_match",
            evidence_ids=[e.evidence_id for e in observations],
        )
        return observations
