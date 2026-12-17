"""anytok — Ultra-fast 100% offline pre-flight LLM & RAG token engine (809 models, 49 embedded vocabularies)."""

from ._anytok import (
    __version__,
    audit,
    count_batch,
    count_raw,
    fit,
    is_exact_model,
    list_models,
    py_compare as compare,
    py_count as count,
    py_xray as xray,
    sync,
    version,
)

__all__ = [
    "__version__",
    "version",
    "count_raw",
    "count_batch",
    "is_exact_model",
    "count",
    "xray",
    "compare",
    "audit",
    "fit",
    "sync",
    "list_models",
]
