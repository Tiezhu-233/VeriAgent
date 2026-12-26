"""Bounded ReAct loop. Each invocation owns all mutable task state."""

import json
import time
from pathlib import Path

from src.data.manifest import fingerprint
from src.data.records import ClaimInput
from src.retrieval.service import ingest
from src.services.checks import Dependencies

from .budget import Stop
from .context import ContextBuilder
from .contracts import RequestEvidence, VerdictCandidate
from .finalize import assess_candidate, finalize
from .loop import choose_next_source
from .model_client import ModelReply, ModelRequest
from .parser import AgentOutputParser, ParseError, parse_action
from .planner import plan, replan
from .prompts import templates
from .state import AgentEpisode, AgentTurn, RunState
from .tools import ToolExecutor


def _generate(state, deps):
    messages, shown, allowed, limit, output = ContextBuilder().build(state)
    start = time.perf_counter()
    while not deps.model_lock.acquire(timeout=min(0.05, state.budget.remaining())):
        state.budget.check()
    try:
        queue_ms = round((time.perf_counter() - start) * 1000, 3)
        call = state.budget.reserve("model_calls")
        req = ModelRequest(messages, limit, output, state.budget.remaining())
        try:
            if deps.model is None:
                value = deps.replay.response(state.case.claim_id, "model", call - 1)
                reply = ModelReply(
                    value if isinstance(value, str) else json.dumps(value), "scripted"
                )
            elif hasattr(deps.model, "generate"):
                reply = deps.model.generate(req)
            else:
                reply = ModelReply(deps.model.chat(messages), type(deps.model).__name__)
            state.budget.check()
        except Exception as exc:
            code = (
                str(exc)
                if isinstance(exc, Stop)
                else "provider_timeout"
                if isinstance(exc, TimeoutError)
                else "model_error"
            )
            state.events.emit("model", "generate", "error", code, start=start, call_id=call)
            raise Stop(code) from None
    finally:
        deps.model_lock.release()
    if (
        reply.input_tokens
        and reply.input_tokens > limit
        or reply.output_tokens
        and reply.output_tokens > output
    ):
        raise Stop("context_overflow")
    state.image_used |= reply.image_count > 0
    for name in ("input_tokens", "output_tokens"):
        tokens = getattr(reply, name)
        if tokens is not None:
            setattr(state, name, (getattr(state, name) or 0) + tokens)
    state.store.mark_shown(call, shown)
    state.events.emit(
        "model",
        "generate",
        start=start,
        evidence_ids=[e.evidence_id for e in shown],
        call_id=call,
        allowed=allowed,
        model=reply.model,
        adapter=reply.adapter,
        image_count=reply.image_count,
        prompt_version=templates()["version"],
        input_tokens=reply.input_tokens,
        output_tokens=reply.output_tokens,
        finish_reason=reply.finish_reason,
        peak_gpu_bytes=reply.peak_gpu_bytes,
        queue_ms=queue_ms,
        inference_ms=reply.duration_ms,
    )
    return parse_action(reply.text)


def _invoke(state, executor, name, args):
    state.phase = "COLLECT"
    start = time.perf_counter()
    result = executor.execute(name, args)
    state.actions.append(name)
    state.turns.append(
        AgentTurn(
            "tool" if state.agent["use_tool_role"] else "user",
            name,
            tool_result={"success": result.success, "error": result.error},
        )
    )
    state.events.emit(
        "tool",
        name,
        "ok" if result.success else "error",
        result.error,
        start=start,
        new_evidence=result.new_evidence,
    )
    if not result.success:
        state.feedback = result.error
        if result.error in (
            "invalid_action",
            "invalid_source",
            "action_blocked",
            "repeat_query",
            "invalid_subclaim",
            "image_missing",
        ):
            state.stalled += 1
        else:
            raise Stop(result.error)
    else:
        state.feedback = name + (
            " completed" if result.new_evidence else " returned no new evidence"
        )
        state.stalled = 0 if result.new_evidence else state.stalled + 1
    return result


def _run(state, deps, sources):
    cfg = state.agent
    executor = ToolExecutor(
        state=state, service=deps.retrieval, query_engine=deps.query_engine, vision=deps.vision
    )
    state.budget.check()
    if state.cfg["input"]["image_policy"] == "required" and (
        state.case.image_missing
        or not state.images
        or any(not Path(p).is_file() for p in state.images.values())
    ):
        raise Stop("image_missing")
    plan(state)
    single = state.mode in ("single_rag", "no_retrieval")
    if state.mode != "no_retrieval":
        if sources is not None or state.cfg["retrieval"]["backend"] == "given":
            if sources is None:
                raise Stop("given_evidence_missing")
            for doc in sources:
                try:
                    ingest(state, doc)
                except Stop as exc:
                    state.events.emit("rejected", error_code=str(exc))
            state.successful_checks += 1
        elif cfg["force_initial_search"] or single:
            _invoke(
                state,
                executor,
                "web_search",
                {
                    "query": state.case.text,
                    "num_results": min(10, state.cfg["search"]["results_per_engine"]),
                },
            )
        if cfg["vision_lookup"] and state.images:
            _invoke(
                state,
                executor,
                "verify_image",
                {"image_id": next(iter(state.images)), "focus": "publication date"},
            )
    reason = "turn_limit"
    for turn in range(cfg["max_turns"]):
        state.phase = "ASSESS"
        action = _generate(state, deps)
        if isinstance(action, ParseError):
            state.events.emit("parse", outcome="error", error_code=action.code)
            if (
                single
                or state.repairs
                or turn + 1 == cfg["max_turns"]
                or not state.budget.left()["model_calls"]
            ):
                raise Stop("parse_error")
            state.repairs += 1
            state.feedback = "Return exactly one valid JSON action."
            continue
        name, args = action.name, action.arguments
        state.turns.append(AgentTurn("assistant", name, tool_call=action.model_dump()))
        state.events.emit("action", name, source=action.source)
        key = (args.get("subclaim_id"), name, fingerprint(args))
        repeated = key in state.history
        state.history.add(key)
        if name == "submit_verdict":
            state.candidate = VerdictCandidate(**args)
            state.candidate_call = state.budget.used["model_calls"]
            review = assess_candidate(
                state.candidate, state.store, state.candidate_call, state.pending
            )
            reason = review.reason
            if review.can_publish or single or repeated:
                break
            if state.candidate.verdict == "Unverifiable":
                if not (
                    cfg["planner_enabled"]
                    and state.candidate.missing_facts
                    and state.followups < cfg["max_followup_rounds"]
                    and turn + 1 < cfg["max_turns"]
                    and state.budget.left()["model_calls"]
                    and state.cfg["retrieval"]["backend"] != "given"
                ):
                    break
                req = RequestEvidence(
                    subclaim_id=state.candidate.subclaim_id,
                    missing_fact=state.candidate.missing_facts[0],
                )
                query = replan(state, req)
                if not query:
                    break
                state.followups += 1
                _invoke(
                    state,
                    executor,
                    "web_search",
                    {
                        "query": query,
                        "missing_fact": req.missing_fact,
                        "subclaim_id": req.subclaim_id,
                    },
                )
                continue
            if state.repairs or turn + 1 >= cfg["max_turns"]:
                break
            if not state.budget.left()["model_calls"]:
                raise Stop("budget_exhausted")
            state.repairs += 1
            sid = choose_next_source(state)
            if sid and state.budget.left()["model_calls"] and state.budget.left()["fetch_attempts"]:
                _invoke(state, executor, "fetch_page_content", {"source_id": sid})
            state.feedback = reason + ". Cite exact visible passages or specify missing facts."
            continue
        if single:
            raise Stop("action_blocked")
        if name == "web_search" and args.get("missing_fact"):
            state.focus = args["subclaim_id"]
            state.gaps = [args["missing_fact"]]
            state.events.emit("replan", outcome="missing_fact", subclaim_id=state.focus)
        if repeated or state.stalled >= cfg["max_no_progress"]:
            reason = "no_new_evidence"
            break
        if turn + 1 >= cfg["max_turns"] or not state.budget.left()["model_calls"]:
            raise Stop("budget_exhausted")
        if name in ("needs_more_info", "web_search"):
            if state.followups >= cfg["max_followup_rounds"] and state.queries:
                reason = "followup_limit"
                break
            if name == "needs_more_info":
                req = RequestEvidence(**args)
                query = replan(state, req)
                if not query:
                    if state.repairs:
                        reason = "no_new_evidence"
                        break
                    state.repairs += 1
                    state.feedback = "Specify one new query."
                    continue
                name, args = (
                    "web_search",
                    {
                        "query": query,
                        "missing_fact": req.missing_fact,
                        "subclaim_id": req.subclaim_id,
                    },
                )
            if state.queries:
                state.followups += 1
        _invoke(state, executor, name, args)
    if state.candidate is None and state.repairs and not state.actions:
        raise Stop("parse_error")
    return reason


def run_case(
    case, dependencies, *, sources=None, cancelled=lambda: False, sink=None, run_id=None
) -> AgentEpisode:
    state = RunState(case, dependencies.cfg, cancelled, sink)
    if run_id:
        state.run_id = state.events.run_id = run_id
    try:
        reason = _run(state, dependencies, sources)
    except Stop as exc:
        reason = str(exc)
        return finalize(
            state, reason, failure=reason != "budget_exhausted" or not state.successful_checks
        )
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        return finalize(state, "invalid_response", failure=True)
    return finalize(state, reason)


class FactCheckAgent:
    def __init__(
        self,
        model_client,
        tool_executor,
        max_turns=10,
        max_searches=8,
        verbose=True,
        top_k_context=5,
        max_context_length=2000,
        force_initial_search=True,
        verdict_prompt_style="direct",
        use_tool_role=False,
    ):
        cfg = tool_executor.state.cfg
        agent = {
            **cfg["agent"],
            "max_turns": max_turns,
            "max_searches": max_searches,
            "top_k_context": top_k_context,
            "max_context_length": max_context_length,
            "force_initial_search": force_initial_search,
            "verdict_prompt_style": verdict_prompt_style,
            "use_tool_role": use_tool_role,
            "verbose": verbose,
        }
        self.dependencies = Dependencies(
            {**cfg, "agent": agent},
            model_client,
            tool_executor.service,
            query_engine=tool_executor.query_engine,
            vision=tool_executor.vision,
        )
        self.client = model_client
        self.executor = tool_executor
        self.output_parser = AgentOutputParser()

    def run(self, claim, image_path=None):
        refs = (image_path,) if image_path and Path(image_path).is_file() else ()
        return run_case(
            ClaimInput(
                fingerprint(claim),
                claim,
                refs,
                image_declared=bool(image_path),
                image_readable=bool(refs),
            ),
            self.dependencies,
        )

    run_case = staticmethod(run_case)
    _parse_direct_verdict = staticmethod(AgentOutputParser.parse_direct_verdict)
    _parse_tool_call = staticmethod(AgentOutputParser().parse_tool_call)
    _parse_needs_more_info = staticmethod(AgentOutputParser.parse_needs_more_info)
