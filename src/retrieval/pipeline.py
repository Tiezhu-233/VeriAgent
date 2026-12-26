"""Batch adapter. Workers own their state, the caller is the only output writer."""

import asyncio
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.agent.budget import Stop
from src.agent.query_engine import QueryPlan, plan_queries
from src.agent.state import RunState
from src.data.loaders import adapt, identifier, iter_objects
from src.data.manifest import digest, fingerprint
from src.data.records import ClaimInput
from src.observability.writer import append
from src.services.checks import build_dependencies
from src.utils.config_loader import load_settings, redact


@dataclass
class RetrievalResult:
    id: str
    claim: str
    query_keywords: str = ""
    query_question: str = ""
    source_hint: str = ""
    search_results: list = field(default_factory=list)
    fetched_contents: list = field(default_factory=list)
    reranked_documents: list = field(default_factory=list)
    status: str = "pending"
    error: str = ""
    usage: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    config_id: str = ""
    as_of: str | None = None


def create_default_config():
    return load_settings()


class RetrievalPipeline:
    def __init__(self, config, dependencies=None):
        overrides = dict(config)
        run = overrides.setdefault("run", {}).copy()
        for k in ("num_results", "fetch_content", "snippet_fallback", "max_fetch_candidates"):
            if k in overrides:
                run[k] = overrides.pop(k)
        if "output_dir" in overrides:
            overrides["output"] = {"output_dir": overrides.pop("output_dir")}
        overrides["run"] = run
        self.config = load_settings(overrides=overrides)
        resources = {
            k: digest(v)
            for k, v in self.config["retrieval"].items()
            if k in ("corpus", "snapshots") and v
        }
        self.config_id = fingerprint([redact(self.config), self.config["retrieval"], resources])
        self.deps = dependencies or build_dependencies(self.config, model=False)
        self.output_dir = Path(self.config["output"].get("output_dir", "runs/retrieval"))
        self.fetch_content = run.get("fetch_content", True)

    @staticmethod
    def load_predictions(filepath, limit=None):
        rows = []
        for n, row in iter_objects(filepath):
            if "messages" in row:
                case = adapt(row, Path(filepath)).claim
                row = {"claim_id": case.claim_id, "claim": case.text, "as_of": case.as_of}
            identifier(row)
            rows.append(row)
            if len(rows) == limit:
                break
        if not rows or limit is not None and limit <= 0:
            raise ValueError("empty input or invalid limit")
        if len(set(map(identifier, rows))) != len(rows):
            raise ValueError("duplicate claim_id")
        return rows

    def extract_query_from_prediction(self, row):
        import json

        text = row.get("claim") or row.get("text")
        if not text:
            for msg in row.get("prompt_messages", []):
                if msg["role"] == "user" and "Claim:" in msg["content"]:
                    text = msg["content"].partition("Claim:")[2].splitlines()[0].strip()
                    break
        if not text:
            raise ValueError("missing claim")
        pred = row.get("pred_json")
        if not isinstance(pred, dict):
            try:
                pred = json.loads(row.get("pred_text", ""))
            except ValueError:
                pred = {}
        return {
            "claim": text,
            "keywords": pred.get("keywords", ""),
            "question": pred.get("question", ""),
        }

    def process_single(self, prediction, fetch_full_content=True):
        key = identifier(prediction)
        result = RetrievalResult(key, "", config_id=self.config_id)
        state = None
        try:
            q = self.extract_query_from_prediction(prediction)
            state = RunState(
                ClaimInput(key, q["claim"], as_of=prediction.get("as_of")), self.config
            )
            result.as_of = state.case.as_of
            result.claim = q["claim"]
            result.query_keywords = q["keywords"]
            result.query_question = q["question"]
            fixed = [v.strip() for v in [*q["keywords"].split("|"), q["question"]] if v.strip()]
            plan = (
                QueryPlan(tuple(fixed), "predicted")
                if fixed
                else plan_queries(state, result.claim, self.deps.query_engine)
            )
            policy = {
                **self.config["retrieval"],
                "auto_fetch": fetch_full_content and self.fetch_content,
                "fetch_per_round": self.config["run"]["max_fetch_candidates"],
            }
            n = min(10, self.config["run"].get("num_results", 5))
            batch = self.deps.retrieval.retrieve(plan, state, policy, n)
            result.status = batch.status
            result.rejected = batch.rejected
            result.error = ",".join(batch.errors)
            if self.config["output"]["save_raw_results"]:
                result.search_results = [asdict(e) for e in batch.candidates]
            result.fetched_contents = [
                {"snapshot_id": k, "text": v}
                for k, v in state.store.snapshots.items()
                if any(e.snapshot_id == k for e in batch.passages)
            ]
            result.reranked_documents = [
                {
                    **asdict(e),
                    "url": e.canonical_url,
                    "text": e.excerpt,
                    "snippet_only": e.kind == "snippet",
                }
                for e in state.store.select_for_context(
                    result.claim, self.config["rerank"].get("top_k", n)
                )
                if e.kind != "snippet" or self.config["run"].get("snippet_fallback", True)
            ]
        except Exception as exc:
            result.status = "error"
            result.error = str(exc) if isinstance(exc, Stop) else "invalid_prediction"
        if state:
            result.usage = dict(state.budget.used)
            result.events = state.events.items
        return result

    def _prepare(self, predictions, output_file, resume):
        ids = list(map(identifier, predictions))
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("empty batch or duplicate ID")
        path = Path(output_file or self.output_dir / "retrieval_results.jsonl")
        seen = set()
        if path.exists() and resume:
            for _, r in iter_objects(path):
                if r.get("config_id") != self.config_id:
                    raise ValueError("retrieval configuration changed")
                seen.add(identifier(r))
        elif path.exists():
            path.write_text("", encoding="utf8")
        return [row for row in predictions if identifier(row) not in seen], path

    def process_batch(self, predictions, output_file=None, resume=True):
        pending, path = self._prepare(predictions, output_file, resume)
        results = []
        for row in pending:
            item = self.process_single(row)
            append(path, asdict(item))
            results.append(item)
        return results

    async def process_batch_async(self, predictions, output_file=None, resume=True, concurrency=4):
        if concurrency <= 0:
            raise ValueError("invalid concurrency")
        pending, path = self._prepare(predictions, output_file, resume)
        gate = asyncio.Semaphore(concurrency)

        async def worker(i, row):
            async with gate:
                return i, await asyncio.to_thread(self.process_single, row)

        ordered = [None] * len(pending)
        for fut in asyncio.as_completed([worker(i, row) for i, row in enumerate(pending)]):
            idx, item = await fut
            ordered[idx] = item
            await asyncio.to_thread(append, path, asdict(item))
        return ordered
