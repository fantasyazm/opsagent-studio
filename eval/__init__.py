"""顶层 eval 兼容垫片包（实际实现已纳入可分发包 `opsagent.eval`）。"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
