from dataclasses import dataclass


@dataclass
class AgentPolicy:
    """Loop policy decisions separated from the agent orchestration logic."""

    max_turns: int
    use_tool_role: bool = False

    def tool_feedback_role(self) -> str:
        return "tool" if self.use_tool_role else "user"

    def allow_text_fallback(self, turn_idx: int, consecutive_no_tool: int) -> bool:
        return turn_idx >= self.max_turns - 2 or consecutive_no_tool >= 2
