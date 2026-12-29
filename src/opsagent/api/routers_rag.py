"""RAG 同步问答、索引重建与异步 SSE 流式问答路由。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from opsagent.api.deps import (
    AppServices,
    get_services,
    require_api_token,
    safe_sse_error_payload,
    verify_live_mode_auth,
)
from opsagent.rag_engine.pipeline import RAGVariant

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])

MAX_HISTORY_ITEMS = 20
MAX_HISTORY_ROLE_CHARS = 32
MAX_HISTORY_CONTENT_CHARS = 2000


class RAGIngestRequest(BaseModel):
    variant: RAGVariant = Field(default="full")
    force: bool = Field(default=True)


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[dict[str, str]] | None = Field(default=None, max_length=MAX_HISTORY_ITEMS)
    mode: Literal["replay", "live"] | None = Field(default=None)
    variant: RAGVariant = Field(default="full")
    top_k: int = Field(default=5, ge=1, le=12)
    simulate_rerank_timeout: bool = Field(default=False)

    @field_validator("history")
    @classmethod
    def _validate_history_bounds(
        cls,
        value: list[dict[str, str]] | None,
    ) -> list[dict[str, str]] | None:
        if value is None:
            return None
        if len(value) > MAX_HISTORY_ITEMS:
            raise ValueError(f"history 最多允许 {MAX_HISTORY_ITEMS} 条消息。")
        for idx, item in enumerate(value):
            if not isinstance(item, dict):
                raise TypeError(f"history[{idx}] 必须为对象。")
            role = str(item.get("role", ""))
            content = str(item.get("content", ""))
            if len(role) > MAX_HISTORY_ROLE_CHARS:
                raise ValueError(
                    f"history[{idx}].role 超过最大长度限制（{MAX_HISTORY_ROLE_CHARS} 字符）。"
                )
            if len(content) > MAX_HISTORY_CONTENT_CHARS:
                raise ValueError(
                    f"history[{idx}].content 超过最大长度限制（{MAX_HISTORY_CONTENT_CHARS} 字符）。"
                )
        return value


def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/ingest", dependencies=[Depends(require_api_token)])
async def ingest_knowledge_base(
    req: RAGIngestRequest | None = None,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """触发构建或刷新 RAG 知识库索引并返回文档数、跨页表格块数与分块总数。"""
    body = req or RAGIngestRequest()
    pipeline = services.get_rag_pipeline(body.variant)
    chunk_count = await asyncio.to_thread(pipeline.build_index, force=body.force)
    doc_ids = {c.doc_id for c in pipeline.chunks}
    crosspage_tables = sum(
        1 for c in pipeline.chunks if bool(c.metadata.get("merged_crosspage", False))
    )
    return {
        "ok": True,
        "variant": body.variant,
        "document_count": len(doc_ids),
        "chunk_count": chunk_count,
        "crosspage_table_chunks": crosspage_tables,
        "embedding_backend": pipeline.settings.embedding_backend,
        "rerank_backend": pipeline.settings.rerank_backend,
        "embedding_dim": pipeline.retriever.embedding_dim if pipeline.retriever is not None else 0,
        "index_notice": pipeline.last_index_notice,
    }


@router.post("/query")
async def rag_query(
    req: RAGQueryRequest,
    request: Request,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """同步 RAG 混合检索问答接口，返回完整 RAGAnswer JSON。"""
    verify_live_mode_auth(request, services, req.mode)
    pipeline = services.get_rag_pipeline(req.variant)
    answer = await pipeline.aquery(
        req.question,
        history=req.history,
        top_k=req.top_k,
        mode=req.mode,
        simulate_rerank_timeout=req.simulate_rerank_timeout,
    )
    return answer.model_dump()


@router.post("/query/stream")
async def rag_query_stream(
    req: RAGQueryRequest,
    request: Request,
    services: AppServices = Depends(get_services),
) -> StreamingResponse:
    """异步 SSE 流式 RAG 问答，按序推送 intent -> retrieval -> rerank -> token/answer -> citation -> done。"""
    verify_live_mode_auth(request, services, req.mode)
    pipeline = services.get_rag_pipeline(req.variant)

    async def _event_generator():
        try:
            async for item in pipeline.stream_query(
                req.question,
                history=req.history,
                top_k=req.top_k,
                mode=req.mode,
                simulate_rerank_timeout=req.simulate_rerank_timeout,
            ):
                if await request.is_disconnected():
                    break
                yield _format_sse(str(item.get("event", "message")), item.get("data"))
        except Exception as exc:  # noqa: BLE001
            yield _format_sse("error", safe_sse_error_payload(exc))

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
