"""Commit result before progress. Previous attempts are append-only, current results are unique."""

import json
import os
from pathlib import Path
from uuid import uuid4

from src.data.manifest import digest, fingerprint
from src.observability.writer import append, write
from src.services.checks import run_check
from src.utils.config_loader import ROOT, redact


def result_record(case, ep, mode, experiment_id, trace_ref=None):
    return {
        "schema_version": "2.0",
        "experiment_id": experiment_id,
        "run_id": ep.run_id,
        "claim_id": case.claim_id,
        "mode": mode,
        "status": ep.status,
        "stop_reason": ep.stop_reason,
        "verdict": ep.verdict,
        "raw_prediction": ep.raw_prediction,
        "justification": ep.justification,
        "confidence": ep.confidence,
        "citations": ep.citations,
        "missing_facts": ep.missing_facts,
        "image_declared": case.image_declared,
        "image_readable": case.image_readable,
        "image_used": ep.image_used,
        "usage": ep.usage,
        "trace_ref": trace_ref,
        "evidence": [
            {
                "evidence_id": e.evidence_id,
                "source_id": e.source_id,
                "snapshot_id": e.snapshot_id,
                "kind": e.kind,
                "published_at": e.published_at,
                "retrieved_at": e.retrieved_at,
                "start": e.start,
                "end": e.end,
                "shown_in_calls": e.shown_in_calls,
                "final_score": e.final_score,
                "relevance_score": e.relevance_score,
                "credibility_score": e.credibility_score,
                "metadata": e.metadata,
            }
            for e in ep.evidence
            if e.shown_in_calls
        ],
    }


class RunStore:
    def __init__(self, path, cfg, cases, *, ground_truth=None, experiment_id=None, resume=False):
        self.path = Path(path)
        self.folder = self.path.parent
        self.folder.mkdir(exist_ok=True, parents=True)
        self.experiment_id = experiment_id or self.folder.name
        self.mode = cfg["agent"]["verdict_prompt_style"]
        files = {
            k: digest(v) for k, v in cfg["retrieval"].items() if k in ("snapshots", "corpus") and v
        }
        files["prompts"] = digest(ROOT / "config/agent_prompts.yaml")
        data_path = Path(cfg["paths"]["input_dataset"])
        if data_path.is_file():
            files["input"] = digest(data_path)
        files["images"] = {
            c.claim_id: [digest(path) for path in c.image_refs] for c in cases if c.image_refs
        }
        if cfg["agent"]["vision_lookup"] and cfg["vision"]["gallery"]:
            files["gallery"] = digest(cfg["vision"]["gallery"])
        self.fingerprint = fingerprint(
            [
                redact(cfg),
                cfg["retrieval"]["exclude_urls"],
                cfg["retrieval"]["exclude_texts"],
                files,
                cases,
            ]
        )
        self.ids = [c.claim_id for c in cases]
        if not self.ids or len(set(self.ids)) != len(self.ids) or not all(self.ids):
            raise ValueError("invalid case list")
        self.results = {}
        self.manifest = {
            "schema_version": "2.0",
            "experiment_id": self.experiment_id,
            "claim_ids": self.ids,
            "config": redact(cfg),
            "fingerprint": self.fingerprint,
            "resources": files,
            "result_files": [self.path.name],
        }
        if ground_truth:
            self.manifest.update(
                ground_truth=os.path.relpath(ground_truth, self.folder), sha256=digest(ground_truth)
            )
        if self.path.name.casefold() in {"manifest.json", "summary.json", "attempts.jsonl"}:
            raise ValueError("reserved output name")
        manifest_path = self.folder / "manifest.json"
        if manifest_path.exists():
            if not resume:
                raise ValueError("run directory exists, choose --resume or another directory")
            previous = json.loads(manifest_path.read_text(encoding="utf8"))
            if previous != self.manifest:
                raise ValueError("resume manifest mismatch")
        elif self.path.exists():
            raise ValueError("output already exists without a matching manifest")
        if self.path.exists():
            for line in self.path.read_text(encoding="utf8").splitlines():
                r = json.loads(line)
                if (
                    r["experiment_id"] != self.experiment_id
                    or r["mode"] != self.mode
                    or r["claim_id"] not in self.ids
                ):
                    raise ValueError("resume result mismatch")
                if r["claim_id"] in self.results:
                    raise ValueError("duplicate resumed result")
                self.results[r["claim_id"]] = r
        if not manifest_path.exists():
            write(manifest_path, self.manifest)
        elif self.results:
            # A process can stop between committing a result and updating progress.
            write(self.folder / "summary.json", self.summary())

    def record(self, case, deps, *, sources=None, retry_failed=False):
        prev = self.results.get(case.claim_id)
        if prev and not (retry_failed and prev["status"] in ("failed", "cancelled")):
            return prev
        run_id = uuid4().hex
        ref = f"traces/{run_id}.jsonl" if deps.cfg["trace"]["enabled"] else None
        ep = run_check(
            case,
            deps,
            run_id=run_id,
            sink=(lambda e: append(self.folder / ref, e)) if ref else None,
            sources=sources,
        )
        result = result_record(case, ep, self.mode, self.experiment_id, ref)
        if prev:
            append(self.folder / "attempts.jsonl", prev)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                "".join(
                    json.dumps(redact(result if k == case.claim_id else self.results[k])) + "\n"
                    for k in self.ids
                    if k in self.results
                ),
                encoding="utf8",
            )
            tmp.replace(self.path)
        else:
            append(self.path, result)
        self.results[case.claim_id] = result
        write(self.folder / "summary.json", self.summary())
        return result

    def summary(self):
        return {
            "planned": len(self.ids),
            "completed": len(self.results),
            **{
                s: sum(r["status"] == s for r in self.results.values())
                for s in ("resolved", "insufficient_evidence", "failed", "cancelled")
            },
        }
