"""兼容垫片：转发至 `opsagent.eval.run_agent_eval`。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from opsagent.eval.run_agent_eval import (  # noqa: E402
    CATEGORY_ORDER,
    _format_metric_comparison,
    _pct,
    load_dataset,
    main,
    render_bad_cases_md,
    render_live_doc_section,
    render_markdown_report,
    run_eval,
    stratified_sample,
    sync_doc_report,
)

__all__ = [
    "CATEGORY_ORDER",
    "_format_metric_comparison",
    "_pct",
    "load_dataset",
    "main",
    "render_bad_cases_md",
    "render_live_doc_section",
    "render_markdown_report",
    "run_eval",
    "stratified_sample",
    "sync_doc_report",
]

if __name__ == "__main__":
    main()
