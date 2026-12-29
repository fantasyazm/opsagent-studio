"""兼容垫片：转发至 `opsagent.eval.run_api_vs_local_eval`。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from opsagent.eval.run_api_vs_local_eval import (  # noqa: E402
    build_per_question_diff,
    main,
    render_comparison_markdown,
    run_agent_api_rerun,
    run_full_comparison,
    run_rag_backend_group,
)

__all__ = [
    "build_per_question_diff",
    "main",
    "render_comparison_markdown",
    "run_agent_api_rerun",
    "run_full_comparison",
    "run_rag_backend_group",
]

if __name__ == "__main__":
    main()
