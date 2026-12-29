"""评测报告总览与全链路 Trace 只读回放路由（支持 .json/.jsonl、路径穿越防护与脱敏输出）。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from opsagent.api.deps import AppServices, get_services
from opsagent.core.schemas import TraceSpan
from opsagent.core.tracing import (
    TRACE_ID_PATTERN,
    TraceRecorder,
    sanitize_trace_string,
    sanitize_trace_value,
)

router = APIRouter(prefix="/api/v1", tags=["eval-and-traces"])

TRACE_ID_RE = TRACE_ID_PATTERN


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


def _derive_overall_status(spans: list[TraceSpan]) -> str:
    statuses = {s.status for s in spans}
    if "interrupted" in statuses:
        return "interrupted"
    if "error" in statuses:
        return "error"
    if "degraded" in statuses:
        return "degraded"
    return "ok"


def _compute_span_depths(spans: list[TraceSpan]) -> dict[str, int]:
    """根据 parent_id 计算每个 Span 在调用树中的嵌套深度（防环保护）。"""
    parent_map = {s.span_id: s.parent_id for s in spans}
    depths: dict[str, int] = {}
    for sp in spans:
        depth = 0
        cur = sp.parent_id
        visited: set[str] = {sp.span_id}
        while cur and cur in parent_map and cur not in visited and depth < 12:
            visited.add(cur)
            depth += 1
            cur = parent_map.get(cur)
        depths[sp.span_id] = depth
    return depths


def _extract_replay_artifacts(
    sanitized_spans: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str], list[dict[str, Any]]]:
    """从脱敏后的 Span 列表提取结构化工具调用 I/O 摘要与引用来源片段。"""
    tool_calls: list[dict[str, Any]] = []
    citations: list[str] = []
    seen_cits: set[str] = set()
    snippets_by_id: dict[str, dict[str, Any]] = {}

    for sp in sanitized_spans:
        attrs = sp.get("attributes") if isinstance(sp.get("attributes"), dict) else {}
        if sp.get("component") == "mcp_tool" or str(sp.get("name", "")).startswith("mcp:"):
            raw_name = str(attrs.get("tool_name") or str(sp.get("name", "")).removeprefix("mcp:"))
            tool_calls.append(
                {
                    "span_id": sp.get("span_id", ""),
                    "tool_name": raw_name,
                    "server": str(attrs.get("server", "mcp")),
                    "status": str(sp.get("status", "ok")),
                    "blocked": bool(attrs.get("blocked", False)),
                    "latency_ms": float(sp.get("latency_ms", 0.0) or 0.0),
                    "offset_ms": float(sp.get("offset_ms", 0.0) or 0.0),
                    "input_summary": str(attrs.get("input_summary") or "{}"),
                    "output_summary": str(
                        attrs.get("output_summary")
                        or attrs.get("error_message")
                        or ("已阻断" if attrs.get("blocked") else "执行完成")
                    ),
                }
            )

        raw_cits = attrs.get("citations")
        if isinstance(raw_cits, list):
            for c in raw_cits:
                cs = str(c).strip()
                if cs and cs not in seen_cits:
                    seen_cits.add(cs)
                    citations.append(cs)

        raw_snippets = attrs.get("evidence_snippets")
        if isinstance(raw_snippets, list):
            for sn in raw_snippets:
                if not isinstance(sn, dict):
                    continue
                cid = str(sn.get("chunk_id", "")).strip()
                if not cid:
                    continue
                if cid not in snippets_by_id:
                    snippets_by_id[cid] = {
                        "chunk_id": cid,
                        "source_file": str(sn.get("source_file", "")),
                        "page_start": int(sn.get("page_start", 1) or 1),
                        "page_end": int(sn.get("page_end", 1) or 1),
                        "section": str(sn.get("section", "")),
                        "score": round(
                            float(
                                sn.get("rerank_score")
                                if sn.get("rerank_score") is not None
                                else sn.get("score", sn.get("rrf_score", 0.0))
                            ),
                            4,
                        ),
                        "excerpt": str(sn.get("excerpt", ""))[:260],
                    }

    evidence_snippets = [
        {**item, "cited": item["chunk_id"] in seen_cits}
        for item in snippets_by_id.values()
    ]
    return tool_calls, citations, evidence_snippets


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
    status: str | None = Query(default=None, max_length=24),
    q: str | None = Query(default=None, max_length=120),
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """只读列出 data/traces/ 下的合法 `.json`/`.jsonl` Trace 摘要（按修改时间倒序）。"""
    tdir = services.traces_dir
    if not tdir.exists():
        return {"total": 0, "items": []}

    files = TraceRecorder.list_trace_files(traces_dir=tdir)
    q_low = (q or "").strip().lower()
    st_filter = (status or "").strip().lower()

    items: list[dict[str, Any]] = []
    for tid, path in files:
        try:
            spans = TraceRecorder.load_trace(tid, traces_dir=tdir)
        except Exception:  # noqa: BLE001
            continue
        if not spans:
            continue
        root = next((s for s in spans if s.parent_id is None), spans[0])
        overall_status = _derive_overall_status(spans)
        if st_filter and overall_status != st_filter:
            continue

        root_name = sanitize_trace_string(root.name)
        if q_low and q_low not in tid.lower() and q_low not in root_name.lower() and q_low not in root.component.lower():
            continue

        tool_count = sum(
            1 for s in spans if s.component == "mcp_tool" or s.name.startswith("mcp:")
        )
        cit_set: set[str] = set()
        for s in spans:
            raw_c = s.attributes.get("citations") if isinstance(s.attributes, dict) else None
            if isinstance(raw_c, list):
                cit_set.update(str(c) for c in raw_c if str(c).strip())

        items.append(
            {
                "trace_id": tid,
                "format": path.suffix.lstrip(".").lower(),
                "root_name": root_name,
                "component": root.component,
                "start_time": spans[0].start_time,
                "total_latency_ms": round(
                    max((s.latency_ms for s in spans), default=0.0), 2
                ),
                "span_count": len(spans),
                "tool_count": tool_count,
                "citation_count": len(cit_set),
                "tokens_in": sum(s.tokens_in for s in spans),
                "tokens_out": sum(s.tokens_out for s in spans),
                "status": overall_status,
                "mode": sanitize_trace_string(str(root.attributes.get("mode", "replay"))),
            }
        )
        if len(items) >= limit:
            break

    return {"total": len(items), "items": items}


@router.get("/traces/{trace_id}")
async def get_trace_detail(
    trace_id: str,
    services: AppServices = Depends(get_services),
) -> dict[str, Any]:
    """只读返回指定 trace_id 的完整脱敏 Span、节点时间线、工具调用摘要与引用来源片段。"""
    if not TRACE_ID_RE.match(trace_id):
        raise HTTPException(status_code=400, detail="非法 trace_id 格式")

    try:
        spans = TraceRecorder.load_trace(trace_id, traces_dir=services.traces_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not spans:
        raise HTTPException(status_code=404, detail=f"未找到 Trace 记录: {trace_id}")

    ordered = sorted(spans, key=lambda s: s.start_time)
    depths = _compute_span_depths(ordered)
    start_ts_list = [_parse_iso(s.start_time) for s in ordered]
    valid_starts = [t for t in start_ts_list if t is not None]
    min_start = min(valid_starts) if valid_starts else 0.0

    span_dicts: list[dict[str, Any]] = []
    max_end_offset = 0.0
    for sp, st_ms in zip(ordered, start_ts_list, strict=True):
        offset_ms = round(max(0.0, (st_ms - min_start) if st_ms is not None else 0.0), 2)
        end_offset = round(offset_ms + float(sp.latency_ms), 2)
        max_end_offset = max(max_end_offset, end_offset)
        d = sp.model_dump()
        d["name"] = sanitize_trace_string(str(d.get("name", "")))
        if d.get("error_type"):
            d["error_type"] = sanitize_trace_string(str(d["error_type"]))
        d["attributes"] = sanitize_trace_value(d.get("attributes") or {})
        d["offset_ms"] = offset_ms
        d["end_offset_ms"] = end_offset
        d["depth"] = depths.get(sp.span_id, 0)
        span_dicts.append(d)

    root = next((s for s in ordered if s.parent_id is None), ordered[0])
    tool_calls, citations, evidence_snippets = _extract_replay_artifacts(span_dicts)
    total_duration_ms = round(max(max_end_offset, 1.0), 2)

    return {
        "trace_id": trace_id,
        "root_name": sanitize_trace_string(root.name),
        "component": root.component,
        "status": _derive_overall_status(ordered),
        "mode": sanitize_trace_string(str(root.attributes.get("mode", "replay"))),
        "start_time": ordered[0].start_time,
        "span_count": len(span_dicts),
        "total_duration_ms": total_duration_ms,
        "tokens_in": sum(s.tokens_in for s in ordered),
        "tokens_out": sum(s.tokens_out for s in ordered),
        "spans": span_dicts,
        "tool_calls": tool_calls,
        "citations": citations,
        "evidence_snippets": evidence_snippets,
    }
