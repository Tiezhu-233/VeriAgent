"""Load YAML before expanding environment variables. CLI values take precedence."""

import os
import re
import shutil
from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    ValidationError,
)

ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path=None):
    return yaml.safe_load(
        Path(config_path or ROOT / "config/config.yaml").read_text(encoding="utf-8-sig")
    )


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class BudgetSettings(Section):
    max_model_calls: PositiveInt = 10
    max_querygen_calls: NonNegativeInt = 3
    max_search_attempts: NonNegativeInt = 12
    max_fetch_attempts: NonNegativeInt = 5
    max_vision_calls: NonNegativeInt = 3
    deadline_s: PositiveFloat = 90
    max_input_tokens_per_call: PositiveInt = 4096
    max_output_tokens_per_call: PositiveInt = 1024
    retries: NonNegativeInt = 1
    backoff_s: PositiveFloat = 0.1


class AgentSettings(Section):
    verdict_prompt_style: Literal["react", "react_rag", "direct", "single_rag", "no_retrieval"] = (
        "react_rag"
    )
    max_turns: PositiveInt = 10
    max_searches: NonNegativeInt = 8
    top_k_context: PositiveInt = 5
    max_context_length: PositiveInt = 6000
    max_followup_rounds: NonNegativeInt = 1
    max_no_progress: PositiveInt = 2
    force_initial_search: bool = True
    use_tool_role: bool = False
    verbose: bool = False
    planner_enabled: bool = False
    cross_round_rerank: bool = True
    vision_lookup: bool = False


class Model(Section):
    backend: Literal["scripted", "qwen", "openai"] = "qwen"
    base_model_path: str = "Qwen/Qwen2-VL-7B-Instruct"
    lora_adapter_path: str | None = None
    device: str = "auto"
    max_new_tokens: PositiveInt = 1024
    do_sample: bool = False
    temperature: float = 0.1
    repetition_penalty: float = 1.2
    base_url: str = "http://localhost:8000/v1"
    api_key: str = ""
    supports_vision: bool = False
    context_window: PositiveInt = 8192


class Input(Section):
    format: Literal["auto", "json", "jsonl", "qwen"] = "auto"
    image_policy: Literal["required", "optional", "disabled"] = "optional"
    root: str | None = None


class Retrieval(Section):
    backend: Literal["online", "replay", "corpus", "given"] = "online"
    on_cache_miss: Literal["fail"] = "fail"
    snapshots: str | None = None
    corpus: str | None = None
    exclude_domains: list[str] = ["fullfact.org"]
    exclude_urls: list[str] = []
    exclude_texts: list[str] = []
    require_date: bool = False
    auto_fetch: bool = True
    fetch_per_round: PositiveInt = 3


class Engine(Section):
    api_key: str = ""
    enabled: bool = True
    search_depth: Literal["basic", "advanced"] = "basic"
    topic: str = "general"
    include_answer: bool = False
    include_raw_content: bool = False
    max_retries: NonNegativeInt = 1
    base_backoff: PositiveFloat = 0.1
    timeout: PositiveFloat = 30
    engine: str = "google"
    cx: str = ""


class Search(Section):
    engines: list[Literal["tavily", "google", "bing", "serpapi", "duckduckgo"]] = ["duckduckgo"]
    mode: Literal["parallel", "fallback"] = "fallback"
    results_per_engine: PositiveInt = 5
    min_results: PositiveInt = 1
    delay: float = 0
    tavily: Engine = Engine()
    google: Engine = Engine()
    bing: Engine = Engine()
    serpapi: Engine = Engine()
    duckduckgo: Engine = Engine()


class Fetch(Section):
    timeout: PositiveFloat = 15
    max_workers: PositiveInt = 4
    max_content_length: PositiveInt = 50000
    max_bytes: PositiveInt = 2097152
    min_paragraph_length: NonNegativeInt = 20
    user_agent: str = "VeriAgent/2.0"


class Filtering(Section):
    min_text_length: NonNegativeInt = 1
    max_text_length: PositiveInt = 50000
    blocked_domains: list[str] = []


class Rerank(Section):
    strategy: Literal["bm25", "hybrid", "embedding"] = "bm25"
    top_k: PositiveInt = 10
    weights: dict[str, float] = {"relevance": 0.6, "credibility": 0.3}
    embedding_model: str = "all-MiniLM-L6-v2"
    filter: Filtering = Filtering()
    custom_credibility: dict[str, float] = {}


class Run(Section):
    num_results: PositiveInt = 5
    max_fetch_candidates: PositiveInt = 20
    fetch_content: bool = True
    snippet_fallback: bool = True
    resume: bool = True
    batch_size: PositiveInt = 10


class Output(Section):
    output_dir: str = "runs/retrieval"
    format: Literal["jsonl"] = "jsonl"
    save_raw_results: bool = False
    save_full_content: bool = False


class QueryEngine(Section):
    enabled: bool = False
    model_dir: str | None = None
    allow_domains: list[str] = []
    rerank: dict = {}


class Trace(Section):
    enabled: bool = True
    store_raw_content: Literal[False] = False


class Paths(Section):
    input_dataset: str = "Qwen2-VL/data_qwen/test_qwen.json"
    image_dir: str | None = None
    reference_dataset: str | None = None
    output_file: str = "runs/default/results.jsonl"


class Vision(Section):
    gallery: str | None = None
    ocr: bool = False
    tesseract_cmd: str | None = None


class Settings(Section):
    profile: str = "default"
    root: str = str(ROOT)
    input: Input = Input()
    agent: AgentSettings = AgentSettings()
    model: Model = Model()
    budget: BudgetSettings = BudgetSettings()
    retrieval: Retrieval = Retrieval()
    search: Search = Search()
    query_engine: QueryEngine = QueryEngine()
    fetch: Fetch = Fetch()
    paths: Paths = Paths()
    trace: Trace = Trace()
    vision: Vision = Vision()
    rerank: dict = {}
    output: Output = Output()
    run: Run = Run()
    llm_rerank: dict = {}
    benchmark: dict = {}


def merge(base, updates):
    out = dict(base)
    for key, value in updates.items():
        if value is None or value == "":
            continue
        out[key] = merge(out.get(key, {}), value) if isinstance(value, dict) else value
    return out


def environment_value(key):
    if key in os.environ:
        return os.environ[key]
    dotenv = ROOT / ".env"
    if dotenv.is_file():
        for line in dotenv.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() == key:
                return value.strip().strip(chr(34) + chr(39))
    return ""


def expand(value):
    if isinstance(value, dict):
        return {k: expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [expand(v) for v in value]
    if isinstance(value, str):
        return re.sub(r"\$\{(\w+)\}", lambda m: environment_value(m[1]), value)
    return value


def redact(value):
    if isinstance(value, dict):
        return {
            k: "***"
            if re.search(
                r"api_key|password|secret|access_token|authorization|^cx$|exclude_texts|exclude_urls",
                str(k),
                re.I,
            )
            else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str):
        return re.sub(
            r"(?i)(?:\b(?:tvly-|sk-|hf_)[\w-]{12,}|(?:bearer\s+|[?&](?:key|token|api_key)=)[^\s&]+)",
            "***",
            value,
        )
    return value


def load_settings(path=None, overrides=None):
    data = expand(load_config(path) if path else {})
    if not isinstance(data, dict):
        raise ValueError("configuration must be an object")
    merged = merge(data, overrides or {})
    try:
        cfg = Settings.model_validate(merged).model_dump()
        for obj in (cfg, cfg["query_engine"]):
            if obj["rerank"]:
                obj["rerank"] = Rerank.model_validate(obj["rerank"]).model_dump()
    except ValidationError as exc:
        raise ValueError(
            "Invalid configuration: "
            + ", ".join(".".join(map(str, x["loc"])) for x in exc.errors())
        ) from None
    if cfg["model"]["context_window"] <= min(
        cfg["model"]["max_new_tokens"], cfg["budget"]["max_output_tokens_per_call"]
    ):
        raise ValueError("Insufficient model context window")
    if cfg["retrieval"]["backend"] == "replay":
        if cfg["query_engine"]["model_dir"] or any(
            o["rerank"].get("strategy", "bm25") != "bm25" for o in (cfg, cfg["query_engine"])
        ):
            raise ValueError("replay requires local deterministic query expansion and bm25")
    root = (ROOT / cfg["root"]).resolve()
    cfg["root"] = str(root)
    for section, keys in {
        "paths": ["input_dataset", "image_dir", "output_file", "reference_dataset"],
        "input": ["root"],
        "model": ["lora_adapter_path"],
        "query_engine": ["model_dir"],
        "retrieval": ["snapshots", "corpus"],
        "vision": ["gallery"],
        "output": ["output_dir"],
    }.items():
        for k in keys:
            value = cfg[section].get(k)
            if k == "lora_adapter_path" and value == "none":
                cfg[section][k] = None
            elif value:
                cfg[section][k] = str((root / value).resolve())
    base = cfg["model"]["base_model_path"]
    if base.startswith((".", "/")) or (root / base).exists():
        cfg["model"]["base_model_path"] = str((root / base).resolve())
    return cfg


def preflight(cfg, *, model=True, retrieval=True):
    m = cfg["model"]
    r = cfg["retrieval"]
    if model and m["backend"] == "scripted" and r["backend"] == "online" and retrieval:
        raise ValueError("scripted replay requires an offline retrieval backend")
    if model and m["backend"] == "qwen":
        base = m["base_model_path"]
        if not Path(base).is_dir() and not re.fullmatch(r"[\w.-]+/[\w.-]+", base):
            raise ValueError("base model missing")
        adapter = m["lora_adapter_path"]
        if adapter and not any(
            (Path(adapter) / f).is_file()
            for f in ("adapter_model.bin", "adapter_model.safetensors")
        ):
            raise ValueError("LoRA weights missing")
    if model and m["backend"] == "openai":
        if m["lora_adapter_path"]:
            raise ValueError("remote adapter must be configured on server")
        if not m["api_key"]:
            raise ValueError("model.api_key missing")
        if cfg["input"]["image_policy"] == "required" and not m["supports_vision"]:
            raise ValueError("vision unsupported")
    if retrieval and r["backend"] == "online":
        if not cfg["search"]["engines"]:
            raise ValueError("search engines missing")
        for name in cfg["search"]["engines"]:
            engine = cfg["search"][name]
            if name != "duckduckgo" and not engine.get("api_key"):
                raise ValueError(f"{name}.api_key missing")
            if name == "google" and not engine.get("cx"):
                raise ValueError("google.cx missing")
    if retrieval and cfg["query_engine"]["enabled"] and (q := cfg["query_engine"]["model_dir"]):
        if not any(Path(q).glob("*.safetensors")) and not any(Path(q).glob("*.bin")):
            raise ValueError("QueryGen weights missing")
    if (retrieval and r["backend"] == "replay") or (model and m["backend"] == "scripted"):
        if not r["snapshots"] or not Path(r["snapshots"]).is_file():
            raise ValueError("replay snapshots missing")
    if retrieval and r["backend"] == "corpus" and not Path(r["corpus"] or "").is_file():
        raise ValueError("corpus missing")
    if cfg["agent"]["vision_lookup"]:
        vis = cfg["vision"]
        if vis["ocr"] and not shutil.which(
            vis["tesseract_cmd"] or environment_value("TESSERACT_CMD") or "tesseract"
        ):
            raise ValueError("Tesseract missing")
        if not vis["ocr"] and not Path(vis["gallery"] or "").is_file():
            raise ValueError("image gallery missing")
