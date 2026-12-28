"""兼容垫片：转发至 `opsagent.eval.build_rag_dataset`。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from opsagent.eval.build_rag_dataset import build_golden_120, save_golden_120  # noqa: E402

__all__ = ["build_golden_120", "save_golden_120"]

if __name__ == "__main__":
    out_path = save_golden_120()
    print(f"Saved RAG golden dataset to {out_path}")
