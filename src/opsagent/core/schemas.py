"""全局 Pydantic v2 强类型数据契约（供 M1 RAG 与 M2/M3 Multi-Agent 共用）。"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """知识库父子分块数据结构。"""

    chunk_id: str = Field(..., description="子块唯一标识，用作 Citation 溯源 ID")
    parent_id: str = Field(..., description="所属父块唯一标识")
    doc_id: str = Field(..., description="所属文档 ID")
    source_file: str = Field(..., description="相对知识库目录的源文件名")
    page_start: int = Field(default=1, ge=1, description="起始页码（1-based）")
    page_end: int = Field(default=1, ge=1, description="结束页码（跨页表格会跨越多页）")
    section: str = Field(default="正文", description="章节标题")
    content: str = Field(..., description="细粒度子块文本（用于检索打分）")
    parent_content: str = Field(..., description="完整父块上下文（用于生成作答）")
    is_table: bool = Field(default=False, description="是否为表格块")
    metadata: dict[str, Any] = Field(default_factory=dict, description="扩展元数据")


class RetrievedChunk(BaseModel):
    """混合检索与重排后的候选块及其多路分数。"""

    chunk: DocumentChunk
    bm25_score: float = Field(default=0.0, description="BM25 稀疏检索得分")
    dense_score: float = Field(default=0.0, description="Dense 向量余弦相似度")
    rrf_score: float = Field(default=0.0, description="RRF 多路融合得分")
    rerank_score: float = Field(default=0.0, description="重排语义相关性得分 [0, 1]")
    rank: int = Field(default=0, ge=0, description="最终排序名次（1-based）")


class RAGAnswer(BaseModel):
    """RAG 结构化输出契约，强制携带 Citation、置信度、拒答与降级标记。"""

    answer: str = Field(..., description="面向用户的最终回答")
    citations: list[str] = Field(default_factory=list, description="核验通过的 chunk_id 引用列表")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0, description="证据支撑置信度")
    refused: bool = Field(default=False, description="是否触发低置信度或超纲拒答")
    refusal_reason: str | None = Field(default=None, description="拒答原因说明")
    intent: str = Field(default="runbook_lookup", description="意图分类结果")
    rewritten_query: str = Field(default="", description="改写后的检索查询")
    degraded: bool = Field(default=False, description="是否触发 Rerank 等下游降级")
    degrade_reason: str | None = Field(default=None, description="降级原因")
    trace_id: str = Field(default="", description="关联的 Trace 追踪 ID")
    mode: str = Field(default="replay", description="运行模式：replay 或 live")
    evidence: list[dict[str, Any]] = Field(default_factory=list, description="召回证据摘要列表")


class TraceSpan(BaseModel):
    """单次节点/工具/检索调用的结构化可观测 Span。"""

    trace_id: str
    span_id: str
    parent_id: str | None = None
    name: str
    component: str
    start_time: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    end_time: str | None = None
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    status: Literal["ok", "error", "degraded", "interrupted"] = "ok"
    error_type: str | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequest(BaseModel):
    """高危运维操作 HITL 审批请求（供 M2/M3 复用）。"""

    approval_id: str
    thread_id: str
    action: str
    target_service: str
    args: dict[str, Any] = Field(default_factory=dict)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "HIGH"
    reason: str
    status: Literal["PENDING", "APPROVED", "REJECTED", "EXECUTED"] = "PENDING"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    decided_at: str | None = None


class AgentStepRecord(BaseModel):
    """Multi-Agent 单步决策与工具执行记录（供 M2/M3 复用）。"""

    step: int
    agent_name: str
    action: str
    tool_name: str | None = None
    summary: str
    latency_ms: float = 0.0
    status: str = "ok"


class AgentDiagnosisResult(BaseModel):
    """Multi-Agent 故障排障最终输出契约（供 M2/M3 复用）。"""

    thread_id: str
    trace_id: str
    incident_summary: str
    root_cause: str
    root_cause_category: str
    affected_services: list[str] = Field(default_factory=list)
    evidence_citations: list[str] = Field(default_factory=list)
    remediation_plan: list[str] = Field(default_factory=list)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    requires_approval: bool = False
    approval_request: ApprovalRequest | None = None
    steps: list[AgentStepRecord] = Field(default_factory=list)
    status: Literal["completed", "waiting_approval", "circuit_broken", "failed"] = "completed"
    mode: str = "replay"
