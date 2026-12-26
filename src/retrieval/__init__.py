"""Optional clients are imported on first use."""

from importlib import import_module

_EXPORTS = {
    "SearchClient": "search_api",
    "ContentFetcher": "fetcher",
    "ContentReranker": "reranker",
    "RetrievalPipeline": "pipeline",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module("." + _EXPORTS[name], __name__), name)
