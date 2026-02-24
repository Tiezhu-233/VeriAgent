"""
Agent-based Fact-Checking Module

Provides a ReAct-style agent that uses tool calling to autonomously
search, fetch, and verify claims — replacing the fixed retrieval pipeline
with an adaptive, multi-turn reasoning loop.
"""

from src.agent.tools import ToolExecutor, TOOLS
from src.agent.agent import FactCheckAgent
from src.agent.model_client import QwenToolCallingClient

__all__ = [
    "ToolExecutor",
    "TOOLS",
    "FactCheckAgent",
    "QwenToolCallingClient",
]
