"""评测报告总览与全链路 Trace 瀑布图查询路由。"""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from opsagent.api.deps import AppServices, get_services
from opsagent.core.tracing import TraceRecorder

router = APIRouter(prefix="/api/v1", tags=["eval-and-traces"])

TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


def _load_json_or_none(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _compact_eval_report(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """返回完整 meta 与各实验组 summary/bad_case_count（省略冗长逐题明细以保持前端轻量秒开）。"""
    if raw is None:
        return None
    variants_out: dict[str, Any] = {}
    for key, val in (raw.get("variants") or {}).items():
        if isinstance(val, dict):
            variants_out[key] = {
                "variant": val.get("variant", key),
                "label": val.get("label", key),
                "chunk_count": val.get("chunk_count"),
                "summary": val.get("summary") or {},
                "bad_case_count": val.get("bad_case_count", len(val.get("bad_cases") or [])),
            }
    return {
        "meta": raw.get("meta") or {},
        "variants": variants_out,
    }


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000.0
    except Exception:  # noqa: BLE001
        return None


@router.get("/eval/reports")
async def get_eval_reports(
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """读取 reports/ 下的真实 JSON 评测报告（严格区分 replay 与 live，缺省返回 null）。"""
    rdir = services.reports_dir
    return {
        "rag_replay": _compact_eval_report(_load_json_or_none(rdir / "eval_rag_replay.json")),
        "agent_replay": _compact_eval_report(_load_json_or_none(rdir / "eval_agent_replay.json")),
        "rag_live": _compact_eval_report(_load_json_or_none(rdir / "eval_rag_live.json")),
        "agent_live": _compact_eval_report(_load_json_or_none(rdir / "eval_agent_live.json")),
    }


@router.get("/traces")
async def list_traces(
    limit: int = Query(default=40, ge=1, le=200),
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """列出最近落盘的 Trace ID 与摘要（按修改时间倒序）。"""
    tdir = services.traces_dir
    if not tdir.exists():
        return {"total": 0, "items": []}

    files = sorted(
        (p for p in tdir.glob("*.jsonl") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )

    items: list[dict[str, Any]] = []
    for path in files[:limit]:
        tid = path.stem
        spans = TraceRecorder.load_trace(tid, traces_dir=tdir)
        if not spans:
            continue
        root = next((s for s in spans if s.parent_id is None), spans[-1])
        total_tokens_in = sum(s.tokens_in for s in spans)
        total_tokens_out = sum(s.tokens_out for s in spans)
        statuses = {s.status for s in spans}
        overall_status = (
            "interrupted"
            if "interrupted" in statuses
            else "error"
            if "error" in statuses
            else "degraded"
            if "degraded" in statuses
            else "ok"
        )
        items.append(
            {
                "trace_id": tid,
                "root_name": root.name,
                "component": root.component,
                "start_time": spans[0].start_time,
                "total_latency_ms": round(
                    max((s.latency_ms for s in spans), default=0.0), 2
                ),
                "span_count": len(spans),
                "tokens_in": total_tokens_in,
                "tokens_out": total_tokens_out,
                "status": overall_status,
                "mode": root.attributes.get("mode", "replay"),
            }
        )
    return {"total": len(files), "items": items}


@router.get("/traces/{trace_id}")
async def get_trace_detail(
    trace_id: str,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """返回指定 trace_id 的完整 Span 列表（含相对起始偏移 offset_ms 供瀑布图渲染）。"""
    if not TRACE_ID_RE.match(trace_id):
        raise HTTPException(status_code=400, detail="非法 trace_id 格式")

    spans = TraceRecorder.load_trace(trace_id, traces_dir=services.traces_dir)
    if not spans:
        raise HTTPException(status_code=404, detail=f"未找到 Trace 记录: {trace_id}")

    # 按 start_time 排序并计算 Gantt 瀑布图偏移
    ordered = sorted(spans, key=lambda s: s.start_time)
    start_ts_list = [_parse_iso(s.start_time) for s in ordered]
    valid_starts = [t for t in start_ts_list if t is not None]
    min_start = min(valid_starts) if valid_starts else 0.0

    # 计算总跨度（保证瀑布图比例合理，不除以 0）
    span_dicts: list[dict[str, Any]] = []
    max_end_offset = 0.0
    for sp, st_ms in zip(ordered, start_ts_list):
        offset_ms = round(max(0.0, (st_ms - min_start) if st_ms is not None else 0.0), 2)
        end_offset = round(offset_ms + float(sp.latency_ms), 2)
        if end_offset > max_end_offset:
            max_end_offset = end_offset
        d = sp.model_dump()
        d["offset_ms"] = offset_ms
        d["end_offset_ms"] = end_offset
        span_dicts.append(d)

    total_duration_ms = round(max(max_end_offset, 1.0), 2)
    return {
        "trace_id": trace_id,
        "span_count": len(span_dicts),
        "total_duration_ms": total_duration_ms,
        "tokens_in": sum(s.tokens_in for s in ordered),
        "tokens_out": sum(s.tokens_out for s in ordered),
        "spans": span_dicts,
    }
