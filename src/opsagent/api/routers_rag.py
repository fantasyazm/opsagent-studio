"""RAG 同步问答、索引重建与异步 SSE 流式问答路由。"""

from __future__ import annotations

import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from opsagent.api.deps import AppServices, get_services
from opsagent.rag_engine.pipeline import RAGVariant

router = APIRouter(prefix="/api/v1/rag", tags=["rag"])


class RAGIngestRequest(BaseModel):
    variant: RAGVariant = Field(default="full")
    force: bool = Field(default=True)


class RAGQueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    history: list[dict[str, str]] | None = Field(default=None)
    mode: Literal["replay", "live"] | None = Field(default=None)
    variant: RAGVariant = Field(default="full")
    top_k: int = Field(default=5, ge=1, le=12)
    simulate_rerank_timeout: bool = Field(default=False)


def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/ingest")
async def ingest_knowledge_base(
    req: RAGIngestRequest | None = None,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """触发构建或刷新 RAG 知识库索引并返回文档数、跨页表格块数与分块总数。"""
    body = req or RAGIngestRequest()
    pipeline = services.get_rag_pipeline(body.variant)
    chunk_count = pipeline.build_index(force=body.force)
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
    }


@router.post("/query")
async def rag_query(
    req: RAGQueryRequest,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """同步 RAG 混合检索问答接口，返回完整 RAGAnswer JSON。"""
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
            yield _format_sse("error", {"error": str(exc)})

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
