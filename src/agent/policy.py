from dataclasses import dataclass


@dataclass
class AgentPolicy:
    max_turns: int
    use_tool_role: bool = False

    def tool_feedback_role(self):
        return "tool" if self.use_tool_role else "user"


def allowed_actions(state, *, for_model=False):
    if state.cancelled():
        return set()
    allowed = {"submit_verdict"}
    if state.mode in ("single_rag", "no_retrieval") and (
        for_model or state.budget.used["model_calls"]
    ):
        return allowed
    if state.mode == "no_retrieval":
        return allowed
    if state.budget.left()["search_actions"] and state.cfg["retrieval"]["backend"] != "given":
        allowed.add("web_search")
    if state.store.sources and state.cfg["retrieval"]["backend"] != "given":
        allowed.add("fetch_page_content")
    if state.images and state.agent["vision_lookup"]:
        allowed.add("verify_image")
    return allowed


def can_retry(error, state):
    return (
        error in ("provider_timeout", "temporary_error")
        and not state.cancelled()
        and state.budget.remaining() > 0
    )
