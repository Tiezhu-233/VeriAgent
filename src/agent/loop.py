from typing import Any, Dict, List, Type


def ensure_minimum_fetch(
    executor,
    claim: str,
    messages: List[Dict[str, Any]],
    episode,
    accumulated_evidence: List[Dict[str, Any]],
    format_tool_result,
    top_k_context: int,
    max_context_length: int,
    tool_feedback_role: str,
    agent_turn_cls: Type,
) -> bool:
    """Ensure one full-page fetch has occurred before concluding."""
    if getattr(executor, "fetch_count", 0) >= 1:
        return True

    target_url = ""
    for hit in accumulated_evidence:
        if isinstance(hit, dict) and hit.get("url"):
            target_url = hit["url"]
            break

    if not target_url:
        return False

    result = executor.execute("fetch_page_content", {"url": target_url})
    tool_msg = format_tool_result(
        result,
        claim=claim,
        accumulated_evidence=accumulated_evidence,
        top_k_context=top_k_context,
        max_context_length=max_context_length,
    )
    tool_feedback = {"role": tool_feedback_role, "content": tool_msg}
    if tool_feedback["role"] == "tool":
        tool_feedback["name"] = "fetch_page_content"
    messages.append(tool_feedback)
    episode.turns.append(agent_turn_cls(role="tool", content=tool_msg, tool_result=result.data))
    return result.success and getattr(executor, "fetch_count", 0) >= 1
