"""兼容垫片：转发至 `opsagent.eval.metrics`。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from opsagent.eval.metrics import (  # noqa: E402
    aggregate_metrics,
    compute_answer_relevancy,
    compute_citation_precision,
    compute_context_recall_at_k,
    compute_faithfulness,
    is_hallucinated,
    percentile,
)

__all__ = [
    "aggregate_metrics",
    "compute_answer_relevancy",
    "compute_citation_precision",
    "compute_context_recall_at_k",
    "compute_faithfulness",
    "is_hallucinated",
    "percentile",
]
