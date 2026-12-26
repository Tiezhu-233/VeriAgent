def choose_next_source(state):
    """Propose an unread independent page. Never do I/O in the planner."""
    read = {e.origin_group for e in state.store.items.values() if e.kind != "snippet"}
    for e in state.store.select_for_context(
        state.case.text, len(state.store.items), focus=state.focus
    ):
        if e.kind == "snippet" and e.origin_group not in read and e.source_id not in state.attempts:
            return e.source_id
    return None
