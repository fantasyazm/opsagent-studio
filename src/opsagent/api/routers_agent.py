"""Multi-Agent 运维排障、SSE 流式事件与 HITL 审批恢复路由。"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from opsagent.api.deps import (
    AppServices,
    get_services,
    require_api_token,
    safe_sse_error_payload,
    verify_live_mode_auth,
)
from opsagent.ops_agent.graph import ThreadConflictError

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


class AgentDiagnoseRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=3000)
    thread_id: str | None = Field(default=None, max_length=120)
    mode: Literal["replay", "live"] | None = Field(default=None)
    max_steps: int | None = Field(default=None, ge=1, le=20)
    max_tool_calls: int | None = Field(default=None, ge=1, le=30)
    max_token_budget: int | None = Field(default=None, ge=200, le=200000)


class ApprovalDecideRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=120)
    decision: Literal["approve", "reject"]
    operator: str = Field(default="ops-admin", min_length=1, max_length=80)
    comment: str = Field(default="", max_length=500)


def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@router.post("/diagnose")
async def agent_diagnose(
    req: AgentDiagnoseRequest,
    request: Request,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """同步执行多智能体排障，高危动作将持久化挂起并返回 status='interrupted'。"""
    verify_live_mode_auth(request, services, req.mode)
    runner = services.get_agent_runner()
    try:
        return await asyncio.to_thread(
            runner.diagnose,
            req.query,
            thread_id=req.thread_id,
            mode=req.mode,
            max_steps=req.max_steps,
            max_tool_calls=req.max_tool_calls,
            max_token_budget=req.max_token_budget,
        )
    except ThreadConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/diagnose/stream")
async def agent_diagnose_stream(
    req: AgentDiagnoseRequest,
    request: Request,
    services: AppServices = Depends(get_services),
) -> StreamingResponse:
    """异步 SSE 流式排障，实时推送 node_start / tool_call / node_end / hitl_interrupt / trace / done。"""
    verify_live_mode_auth(request, services, req.mode)
    runner = services.get_agent_runner()
    if req.thread_id:
        try:
            await asyncio.to_thread(runner.ensure_thread_available, req.thread_id)
        except ThreadConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def _event_generator():
        try:
            async for item in runner.stream_diagnose(
                req.query,
                thread_id=req.thread_id,
                mode=req.mode,
                max_steps=req.max_steps,
                max_tool_calls=req.max_tool_calls,
                max_token_budget=req.max_token_budget,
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


@router.post("/approvals/{approval_id}/decide", dependencies=[Depends(require_api_token)])
async def decide_approval(
    approval_id: str,
    req: ApprovalDecideRequest,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """人工审批恢复接口：唤醒挂起 LangGraph 线程并按幂等状态机执行或中止高危动作。"""
    runner = services.get_agent_runner()
    try:
        return await asyncio.to_thread(
            runner.resume_approval,
            req.thread_id,
            approval_id,
            req.decision,
            req.operator,
            req.comment,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/approvals")
async def list_approvals(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """查询当前 HITL 审批队列（支持按 PENDING/APPROVED/EXECUTED/REJECTED 筛选）。"""
    runner = services.get_agent_runner()
    items = runner.list_approvals(status=status, limit=limit)
    return {"total": len(items), "items": items}


@router.get("/threads/{thread_id}")
async def get_thread_state(
    thread_id: str,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """查询指定 thread_id 在 LangGraph SqliteSaver 中的持久化状态、审批历史与中断载荷。"""
    runner = services.get_agent_runner()
    snapshot = runner.get_thread_state(thread_id)
    if not snapshot.get("found"):
        raise HTTPException(status_code=404, detail=f"未找到持久化线程状态: {thread_id}")
    approvals = runner.approval_store.get_by_thread(thread_id)
    return {
        **snapshot,
        "approvals": approvals,
    }
