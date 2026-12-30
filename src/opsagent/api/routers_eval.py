"""评测报告总览与全链路 Trace 只读回放路由（支持 .json/.jsonl、路径穿越防护与脱敏输出）。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from opsagent.api.deps import AppServices, get_services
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


def _derive_overall_status(statuses: set[str]) -> str:
    if "interrupted" in statuses:
        return "interrupted"
    if "error" in statuses:
        return "error"
    if "degraded" in statuses:
        return "degraded"
    return "ok"


def _compute_span_depths(spans: list[dict[str, Any]]) -> dict[str, int]:
    """根据 parent_id 计算每个 Span 在调用树中的嵌套深度（防环保护）。"""
    parent_map = {str(s.get("span_id", "")): s.get("parent_id") for s in spans}
    depths: dict[str, int] = {}
    for sp in spans:
        sid = str(sp.get("span_id", ""))
        depth = 0
        cur = sp.get("parent_id")
        visited: set[str] = {sid}
        while cur and cur in parent_map and cur not in visited and depth < 12:
            visited.add(cur)
            depth += 1
            cur = parent_map.get(cur)
        depths[sid] = depth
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
            spans = TraceRecorder.load_trace_dicts_from_path(tid, path)
        except Exception:  # noqa: BLE001
            continue
        if not spans:
            continue
        root = next((s for s in spans if s.get("parent_id") is None), spans[0])
        overall_status = _derive_overall_status({str(s.get("status", "ok")) for s in spans})
        if st_filter and overall_status != st_filter:
            continue

        root_name = sanitize_trace_string(str(root.get("name", "")))
        root_comp = str(root.get("component", ""))
        if q_low and q_low not in tid.lower() and q_low not in root_name.lower() and q_low not in root_comp.lower():
            continue

        tool_count = 0
        cit_set: set[str] = set()
        max_lat = 0.0
        tokens_in = 0
        tokens_out = 0
        for s in spans:
            comp = s.get("component")
            sname = str(s.get("name", ""))
            if comp == "mcp_tool" or sname.startswith("mcp:"):
                tool_count += 1
            attrs = s.get("attributes")
            if isinstance(attrs, dict):
                raw_c = attrs.get("citations")
                if isinstance(raw_c, list):
                    for c in raw_c:
                        cs = str(c).strip()
                        if cs:
                            cit_set.add(cs)
            lat = float(s.get("latency_ms", 0.0) or 0.0)
            if lat > max_lat:
                max_lat = lat
            tokens_in += int(s.get("tokens_in", 0) or 0)
            tokens_out += int(s.get("tokens_out", 0) or 0)

        root_attrs = root.get("attributes") if isinstance(root.get("attributes"), dict) else {}
        items.append(
            {
                "trace_id": tid,
                "format": path.suffix.lstrip(".").lower(),
                "root_name": root_name,
                "component": root_comp,
                "start_time": str(spans[0].get("start_time", "")),
                "total_latency_ms": round(max_lat, 2),
                "span_count": len(spans),
                "tool_count": tool_count,
                "citation_count": len(cit_set),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "status": overall_status,
                "mode": sanitize_trace_string(str(root_attrs.get("mode", "replay"))),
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
        path = TraceRecorder._resolve_safe_trace_path(trace_id, traces_dir=services.traces_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if path is None:
        raise HTTPException(status_code=404, detail=f"未找到 Trace 记录: {trace_id}")

    try:
        raw_spans = TraceRecorder.load_trace_dicts_from_path(trace_id, path)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=f"Trace 解析失败: {type(exc).__name__}") from exc

    if not raw_spans:
        raise HTTPException(status_code=404, detail=f"未找到 Trace 记录: {trace_id}")

    ordered = sorted(raw_spans, key=lambda s: str(s.get("start_time", "")))
    depths = _compute_span_depths(ordered)
    start_ts_list = [_parse_iso(s.get("start_time")) for s in ordered]
    valid_starts = [t for t in start_ts_list if t is not None]
    min_start = min(valid_starts) if valid_starts else 0.0

    span_dicts: list[dict[str, Any]] = []
    max_end_offset = 0.0
    statuses: set[str] = set()
    total_tokens_in = 0
    total_tokens_out = 0
    for sp, st_ms in zip(ordered, start_ts_list, strict=True):
        latency_ms = float(sp.get("latency_ms", 0.0) or 0.0)
        offset_ms = round(max(0.0, (st_ms - min_start) if st_ms is not None else 0.0), 2)
        end_offset = round(offset_ms + latency_ms, 2)
        if end_offset > max_end_offset:
            max_end_offset = end_offset
        st_val = str(sp.get("status", "ok"))
        statuses.add(st_val)
        t_in = int(sp.get("tokens_in", 0) or 0)
        t_out = int(sp.get("tokens_out", 0) or 0)
        total_tokens_in += t_in
        total_tokens_out += t_out
        err_type = sp.get("error_type")
        span_id = str(sp.get("span_id", ""))
        span_dicts.append(
            {
                "trace_id": str(sp.get("trace_id") or trace_id),
                "span_id": span_id,
                "parent_id": sp.get("parent_id"),
                "name": sanitize_trace_string(str(sp.get("name", ""))),
                "component": str(sp.get("component", "")),
                "start_time": str(sp.get("start_time", "")),
                "end_time": sp.get("end_time"),
                "latency_ms": latency_ms,
                "tokens_in": t_in,
                "tokens_out": t_out,
                "status": st_val,
                "error_type": sanitize_trace_string(str(err_type)) if err_type else None,
                "attributes": sanitize_trace_value(sp.get("attributes") or {}),
                "offset_ms": offset_ms,
                "end_offset_ms": end_offset,
                "depth": depths.get(span_id, 0),
            }
        )

    root = next((s for s in ordered if s.get("parent_id") is None), ordered[0])
    root_attrs = root.get("attributes") if isinstance(root.get("attributes"), dict) else {}
    tool_calls, citations, evidence_snippets = _extract_replay_artifacts(span_dicts)
    total_duration_ms = round(max(max_end_offset, 1.0), 2)

    return {
        "trace_id": trace_id,
        "root_name": sanitize_trace_string(str(root.get("name", ""))),
        "component": str(root.get("component", "")),
        "status": _derive_overall_status(statuses),
        "mode": sanitize_trace_string(str(root_attrs.get("mode", "replay"))),
        "start_time": str(ordered[0].get("start_time", "")),
        "span_count": len(span_dicts),
        "total_duration_ms": total_duration_ms,
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "spans": span_dicts,
        "tool_calls": tool_calls,
        "citations": citations,
        "evidence_snippets": evidence_snippets,
    }
