"""Single-pass and classification-only baselines use exactly the same inference and citation checks."""

import json
from dataclasses import dataclass, replace
from pathlib import Path

from src.agent.state import RunState
from src.data.loaders import identifier, iter_objects, load_records
from src.data.records import ClaimInput
from src.observability.writer import append, write
from src.retrieval.service import ingest
from src.services.checks import build_dependencies, run_check
from src.storage.run_store import result_record
from src.utils.config_loader import load_settings, redact


@dataclass
class RetrievedContext:
    claim: str
    sources: list
    top_k: int = 3

    def format_context(self):
        state = RunState(
            ClaimInput("context", self.claim),
            load_settings(overrides={"retrieval": {"backend": "given"}}),
        )
        for doc in self.sources:
            ingest(state, doc)
        return (
            "\n".join(e.render() for e in state.store.select_for_context(self.claim, self.top_k))
            or "No external evidence available."
        )


class ContextAwareInference:
    def __init__(
        self,
        base_model_path="Qwen/Qwen2-VL-7B-Instruct",
        lora_adapter_path=None,
        device="auto",
        use_context=True,
        top_k_sources=3,
        max_context_length=1500,
        *,
        max_new_tokens=1024,
        dependencies=None,
    ):
        self.use_context = use_context
        self.top_k_sources = top_k_sources
        self.dependencies = dependencies
        self.cfg = (
            dependencies.cfg
            if dependencies
            else load_settings(
                overrides={
                    "agent": {"max_context_length": max_context_length},
                    "model": {
                        "base_model_path": base_model_path,
                        "lora_adapter_path": lora_adapter_path,
                        "device": device,
                        "max_new_tokens": max_new_tokens,
                    },
                }
            )
        )

    def load_model(self):
        if not self.dependencies:
            self.dependencies = build_dependencies(self.cfg, retrieval=False)
        if hasattr(self.dependencies.model, "load_model"):
            self.dependencies.model.load_model()

    def check(self, case, sources, max_new_tokens=None):
        if not self.dependencies:
            self.load_model()
        mode = "single_rag" if self.use_context else "no_retrieval"
        cfg = {
            **self.cfg,
            "agent": {
                **self.cfg["agent"],
                "verdict_prompt_style": mode,
                "top_k_context": self.top_k_sources,
            },
        }
        if max_new_tokens:
            cfg["model"] = {**cfg["model"], "max_new_tokens": max_new_tokens}
        return run_check(case, replace(self.dependencies, cfg=cfg), sources=sources)

    def infer_single(self, claim, context=None, image_path=None, max_new_tokens=512):
        episode = self.check(
            ClaimInput("single", claim, (image_path,) if image_path else ()),
            context.sources if context else [],
            max_new_tokens,
        )
        return episode.raw_prediction or ""


class RAGInferencePipeline:
    def __init__(
        self,
        inference_module,
        retrieval_results_path,
        test_data_path=None,
        output_path="inference_results.json",
    ):
        self.inference = inference_module
        self.retrieval_results_path = retrieval_results_path
        self.test_data_path = test_data_path
        self.output_path = output_path
        self.retrieval_data = {}
        self.test_data = []

    def load_retrieval_results(self):
        index = {}
        for _, row in iter_objects(self.retrieval_results_path):
            key = identifier(row)
            if key in index:
                raise ValueError(f"duplicate retrieval ID: {key}")
            index[key] = row
        if not index:
            raise ValueError("empty retrieval data")
        self.retrieval_data = index

    def get_context_for_claim(self, claim_id):
        row = self.retrieval_data.get(claim_id)
        if row is None:
            return None
        docs = []
        snapshots = {
            s["snapshot_id"]: s["text"]
            for s in row.get("fetched_contents", [])
            if s.get("snapshot_id")
        }
        for doc in row.get("reranked_documents", []):
            if doc.get("snippet_only") or not doc.get("snapshot_id"):
                continue
            body = snapshots.get(doc["snapshot_id"])
            if not body:
                continue
            from src.data.manifest import fingerprint

            if fingerprint(body) != doc["snapshot_id"]:
                raise ValueError("snapshot mismatch")
            docs.append({**doc, "text": body})
        return RetrievedContext(row.get("claim", ""), docs, self.inference.top_k_sources)

    def select(self, limit=None, images=True, given=False):
        if self.retrieval_results_path and not given:
            self.load_retrieval_results()
        path = self.test_data_path or self.retrieval_results_path
        if not path:
            raise ValueError("data required")
        opts = self.inference.cfg["input"].copy()
        if not images and opts["image_policy"] != "required":
            opts["image_policy"] = "disabled"
        self.test_data = load_records(path, limit=limit, **opts, given=given)
        return self.test_data

    def run_selected(self, rows, given=False, *, persist=False):
        results = []
        mode = "single_rag" if self.inference.use_context else "no_retrieval"
        for row in rows:
            case = row.claim
            ctx = (
                self.get_context_for_claim(case.claim_id)
                if self.inference.use_context and not given
                else None
            )
            sources = row.sources if given else ctx.sources if ctx else []
            if (
                self.inference.use_context
                and not given
                and (not ctx or self.retrieval_data[case.claim_id].get("status") == "error")
            ):
                from src.agent.finalize import finalize

                episode = finalize(
                    RunState(case, self.inference.cfg),
                    "retrieval_error" if ctx else "retrieval_missing",
                    failure=True,
                )
            else:
                episode = self.inference.check(case, sources)
            result = result_record(case, episode, mode, Path(self.output_path).stem)
            if persist and self.inference.cfg["trace"]["enabled"]:
                path = Path(self.output_path)
                ref = Path("traces") / (episode.run_id + ".jsonl")
                for event in episode.events:
                    append(path.parent / ref, event)
                result["trace_ref"] = ref.as_posix()
            if ctx:
                result["retrieval_usage"] = self.retrieval_data[case.claim_id].get("usage")
            result.update(
                prediction=episode.raw_prediction,
                has_context=bool(sources and self.inference.use_context),
                num_sources=len(sources) if self.inference.use_context else 0,
            )
            if persist:
                path = Path(self.output_path)
                append(path.parent / path.stem / "attempts.jsonl", result)
            results.append(result)
        return results

    def run_inference_on_retrieval_results(self, limit=None):
        return self.run_selected(self.select(limit, False))

    def run_inference_with_images(self, base_dir=None, limit=None):
        return self.run_selected(self.select(limit, True))

    def save_results(self, results):
        if str(self.output_path).endswith(".jsonl"):
            path = Path(self.output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "".join(json.dumps(redact(r), ensure_ascii=False) + "\n" for r in results),
                encoding="utf8",
            )
        else:
            write(self.output_path, results)


def create_inference_pipeline(
    retrieval_results_path,
    base_model_path="Qwen/Qwen2-VL-7B-Instruct",
    lora_adapter_path=None,
    test_data_path=None,
    output_path="inference_results.json",
    use_context=True,
    top_k_sources=3,
):
    model = ContextAwareInference(
        base_model_path, lora_adapter_path, use_context=use_context, top_k_sources=top_k_sources
    )
    return RAGInferencePipeline(model, retrieval_results_path, test_data_path, output_path)
