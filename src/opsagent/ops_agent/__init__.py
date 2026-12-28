"""OpsAgent Studio 多智能体编排与幂等 HITL 审批模块。"""

from __future__ import annotations

from typing import Any

from opsagent.ops_agent.approval_store import ApprovalStore, compute_approval_id

__all__ = [
    "ApprovalStore",
    "OpsAgentRunner",
    "SingleReActBaseline",
    "ThreadConflictError",
    "compute_approval_id",
]


def __getattr__(name: str) -> Any:
    if name in ("OpsAgentRunner", "ThreadConflictError"):
        from opsagent.ops_agent import graph as _graph

        return getattr(_graph, name)
    if name == "SingleReActBaseline":
        from opsagent.ops_agent.baseline_react import SingleReActBaseline

        return SingleReActBaseline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
