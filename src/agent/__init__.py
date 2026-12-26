"""Optional clients are imported on first use."""

from importlib import import_module

_EXPORTS = {
    "FactCheckAgent": "agent",
    "ToolExecutor": "tools",
    "TOOLS": "tools",
    "QwenToolCallingClient": "model_client",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module("." + _EXPORTS[name], __name__), name)
