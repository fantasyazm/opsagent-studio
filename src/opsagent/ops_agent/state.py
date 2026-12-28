"""LangGraph Multi-Agent 状态定义（OpsAgentState）。"""

from __future__ import annotations

from typing import Any, TypedDict


class OpsAgentState(TypedDict, total=False):
    """OpsAgent Studio 多智能体排障图状态契约。"""

    # 会话与追踪元信息
    thread_id: str
    trace_id: str
    query: str
    mode: str

    # 调度与预算熔断控制
    next_node: str
    completed_nodes: list[str]
    step_count: int
    max_steps: int
    tool_call_count: int
    max_tool_calls: int
    token_used: int
    max_token_budget: int
    recent_tool_signatures: list[dict[str, Any]]
    circuit_broken: bool
    circuit_break_reason: str | None

    # 线索抽取与多专家证据
    target_service: str | None
    detected_error_code: str | None
    extracted_sql: str | None
    log_findings: dict[str, Any]
    metric_findings: dict[str, Any]
    kb_findings: dict[str, Any]
    security_blocks: list[dict[str, Any]]

    # 执行轨迹与工具审计
    step_records: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]

    # 根因归因、修复计划与 HITL 状态
    root_cause: str
    root_cause_category: str
    severity: str
    affected_services: list[str]
    remediation_plan: list[str]
    proposed_action: dict[str, Any] | None
    risk_level: str
    approval_id: str | None
    approval_status: str | None
    execution_result: dict[str, Any] | None
    final_report: dict[str, Any] | None
