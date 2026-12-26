"""Shared dependency handles. No claim, model history or budget is cached here."""

from dataclasses import dataclass, field
from importlib.util import find_spec
from threading import BoundedSemaphore

from src.agent.model_client import create_model
from src.agent.query_engine import AgentQueryEngine
from src.observability.replay import Replay
from src.retrieval.service import RetrievalService
from src.utils.config_loader import environment_value, preflight


@dataclass
class Dependencies:
    cfg: dict
    model: object = None
    retrieval: object = None
    replay: object = None
    query_engine: object = None
    vision: object = None
    model_lock: object = field(default_factory=lambda: BoundedSemaphore(1))


def build_dependencies(cfg, *, model=True, retrieval=True):
    preflight(cfg, model=model, retrieval=retrieval)
    r = cfg["retrieval"]
    selected = []
    if model and cfg["model"]["backend"] == "qwen":
        selected += ["torch", "transformers", "accelerate", "qwen_vl_utils", "peft"]
    if model and cfg["model"]["backend"] == "openai":
        selected.append("openai")
    if retrieval and r["backend"] == "online":
        selected += ["requests", "bs4"]
    if retrieval and cfg["query_engine"]["enabled"] and cfg["query_engine"]["model_dir"]:
        selected += ["torch", "transformers", "peft"]
    if cfg["agent"]["vision_lookup"] and cfg["vision"]["ocr"]:
        selected.append("pytesseract")
    missing = sorted({name for name in selected if find_spec(name) is None})
    if missing:
        raise ImportError("Missing optional dependencies: " + ", ".join(missing))
    replay = (
        Replay(r["snapshots"])
        if (retrieval and r["backend"] == "replay")
        or (model and cfg["model"]["backend"] == "scripted")
        else None
    )
    engine = (
        AgentQueryEngine.from_config(cfg["query_engine"])
        if retrieval and cfg["query_engine"]["enabled"]
        else None
    )
    vision = None
    if cfg["agent"]["vision_lookup"]:
        from src.vision.provenance import VisionTool

        vision = VisionTool(
            {
                **cfg["vision"],
                "tesseract_cmd": cfg["vision"]["tesseract_cmd"]
                or environment_value("TESSERACT_CMD"),
            }
        )
    return Dependencies(
        cfg,
        create_model(cfg) if model else None,
        RetrievalService(cfg, replay) if retrieval else None,
        replay,
        engine,
        vision,
    )


def run_check(request, dependencies, **kwargs):
    from src.agent.agent import run_case

    return run_case(request, dependencies, **kwargs)
