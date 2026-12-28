"""兼容垫片：转发至 `opsagent.eval.build_agent_dataset`。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from opsagent.eval.build_agent_dataset import (  # noqa: E402
    build_ops_incidents_54,
    save_ops_incidents_54,
)

__all__ = ["build_ops_incidents_54", "save_ops_incidents_54"]

if __name__ == "__main__":
    out_path = save_ops_incidents_54()
    print(f"Saved Agent benchmark dataset to {out_path}")
