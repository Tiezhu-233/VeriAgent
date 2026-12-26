import time
from dataclasses import dataclass

from .state import AgentEpisode


@dataclass(frozen=True)
class Review:
    can_publish: bool
    reason: str
    citations: tuple = ()


def assess_candidate(candidate, store, call_id, required=()):
    if not candidate or candidate.verdict == "Unverifiable":
        return Review(False, "insufficient_evidence")
    if candidate.missing_facts:
        return Review(False, "unresolved_subclaim")
    if not candidate.citations:
        return Review(False, "missing_citations")
    citations = tuple(store.resolve_citation(c, call_id) for c in candidate.citations)
    if not all(citations):
        return Review(False, "invalid_citation")
    ids = {c["subclaim_id"] for c in citations}
    if set(required) - ids or candidate.subclaim_id != "main" and candidate.subclaim_id not in ids:
        return Review(False, "unresolved_subclaim")
    items = [store.items[c["evidence_id"]] for c in citations]
    if candidate.verdict == "Mixture":
        positive = {e.subclaim_id for e in items if e.stance == "support"}
        negative = {e.subclaim_id for e in items if e.stance == "refute"}
        if not any(a != b for a in positive for b in negative):
            return Review(False, "unresolved_subclaim")
    else:
        opposite = "refute" if candidate.verdict == "True" else "support"
        conflicts = {
            e.evidence_id
            for e in store.items.values()
            if e.stance == opposite and e.kind != "snippet" and e.subclaim_id in ids
        }
        if conflicts and (
            not candidate.conflict_resolution
            or conflicts - {e.evidence_id for e in items}
            or all(e.stance == opposite for e in items)
        ):
            return Review(False, "conflicting_sources")
    return Review(True, "evidence_sufficient", citations)


def finalize(state, reason, *, failure=False):
    """Only transition that converts a proposed answer into a published verdict."""
    c = state.candidate
    review = assess_candidate(c, state.store, state.candidate_call, state.pending)
    citations = []
    label = None
    missing = []
    justification = ""
    if state.cancelled() or reason == "cancel_requested":
        status, reason = "cancelled", "cancel_requested"
    elif failure or not state.successful_checks:
        status = "failed"
        if not failure and reason != "budget_exhausted":
            reason = state.last_error or (
                "classification_only"
                if state.mode == "no_retrieval"
                else "minimum_check_incomplete"
            )
    elif review.can_publish and reason == "evidence_sufficient":
        status, label = "resolved", c.verdict
        citations = list(review.citations)
        justification = c.justification
    else:
        status, label = "insufficient_evidence", "Unverifiable"
        gap = {
            "missing_citations": "A visible passage supporting the claim",
            "invalid_citation": "An exact quote from a visible source",
            "conflicting_sources": "An explanation of the conflicting sources",
            "no_new_evidence": "An independent source",
            "unresolved_subclaim": "Evidence for each part of the claim",
            "insufficient_evidence": "A verifiable primary source",
        }
        missing = (
            (c.missing_facts if c else [])
            or state.gaps
            or [gap.get(reason, "Sufficient independent evidence")]
        )
        justification = (
            c.justification
            if c and c.verdict == "Unverifiable"
            else "Missing evidence: " + ", ".join(missing)
        )
    state.phase = "FINALIZE"
    state.stop_reason = reason
    state.events.emit(
        "finalize",
        outcome=status,
        error_code=reason,
        evidence_ids=[c["evidence_id"] for c in citations],
    )
    usage = {
        **state.budget.used,
        "input_tokens": state.input_tokens,
        "output_tokens": state.output_tokens,
        "duration_ms": round((time.perf_counter() - state.budget.start) * 1000, 2),
    }
    return AgentEpisode(
        claim=state.case.text,
        image_path=next(iter(state.images.values()), None),
        turns=state.turns,
        verdict=label,
        justification=justification,
        confidence=c.confidence if status == "resolved" else None,
        num_searches=usage["search_actions"],
        finished=status in ("resolved", "insufficient_evidence"),
        status=status,
        stop_reason=reason,
        raw_prediction=c.verdict if c else None,
        citations=citations,
        missing_facts=missing,
        usage=usage,
        image_used=state.image_used,
        events=state.events.items,
        run_id=state.run_id,
        evidence=list(state.store.items.values()),
    )
