import json

from .budget import Stop
from .policy import allowed_actions
from .prompts import system_prompt


class ContextBuilder:
    def build(self, state):
        budget = state.budget.config
        allowed = sorted(allowed_actions(state, for_model=True))
        system = system_prompt(allowed)
        task = {
            "claim": state.case.text,
            "as_of": state.case.as_of,
            "subclaims": state.pending,
            "focus": state.focus,
            "unresolved": state.gaps[-3:],
            "feedback": state.feedback,
            "images": list(state.images),
        }
        task["previous_actions"] = state.actions[-4:]
        head = json.dumps(task, ensure_ascii=False) + "\nEvidence:\n"
        output = min(budget["max_output_tokens_per_call"], state.cfg["model"]["max_new_tokens"])
        limit = min(
            budget["max_input_tokens_per_call"], state.cfg["model"]["context_window"] - output
        )
        # Conservative byte bound before tokenization. The local backend checks actual visual tokens too.
        left = min(state.agent["max_context_length"], limit - len((system + head).encode()) - 100)
        if left < 0:
            raise Stop("context_overflow")
        selected = state.store.select_for_context(
            state.case.text,
            state.agent["top_k_context"],
            state.agent["cross_round_rerank"],
            state.focus,
        )
        shown = []
        for e in selected:
            line = e.render() + "\n"
            size = len(line.encode())
            if size <= left:
                shown.append(e)
                head += line
                left -= size
        model = state.cfg["model"]
        can_see = model["backend"] == "qwen" or model["supports_vision"]
        content = (
            [{"type": "image", "image": path} for path in state.images.values()] if can_see else []
        )
        content.append({"type": "text", "text": head})
        return (
            [{"role": "system", "content": system}, {"role": "user", "content": content}],
            shown,
            allowed,
            limit,
            output,
        )
