"""评测报告总览与全链路 Trace 只读回放路由（支持 .json/.jsonl、路径穿越防护与脱敏输出）。"""

from __future__ import annotations

import json
import math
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

_VALID_SPAN_STATUSES = frozenset({"ok", "error", "degraded", "interrupted"})
_REQUIRED_SPAN_STR_FIELDS = ("trace_id", "span_id", "name", "component")


def _parse_finite_float(
    value: Any,
    *,
    field_name: str,
    default: float = 0.0,
    allow_none: bool = False,
) -> float:
    """将字段安全转换为有限浮点数，拒绝布尔值、非数字字符串及 NaN/Inf。"""
    if value is None:
        if allow_none:
            return default
        raise ValueError(f"{field_name} 不能为空")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 不能为布尔值")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} 必须为有限数值")
    return num


def _parse_strict_int(
    value: Any,
    *,
    field_name: str,
    default: int = 0,
    allow_none: bool = False,
) -> int:
    """将字段安全转换为有限整数，拒绝布尔值、小数、非数字字符串及 NaN/Inf。"""
    if value is None:
        if allow_none:
            return default
        raise ValueError(f"{field_name} 不能为空")
    if isinstance(value, bool):
        raise ValueError(f"{field_name} 不能为布尔值")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} 必须为有限整数")
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{field_name} 不能为空字符串")
        return int(text)
    raise TypeError(f"{field_name} 必须为整数")


def _assert_finite_json_value(value: Any) -> None:
    """递归校验嵌套 JSON 值不包含 NaN/Inf，避免响应序列化阶段抛出 500。"""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Trace 属性包含非有限浮点数")
    elif isinstance(value, dict):
        for v in value.values():
            _assert_finite_json_value(v)
    elif isinstance(value, list):
        for item in value:
            _assert_finite_json_value(item)


def _validate_span_dict(sp: Any) -> dict[str, Any]:
    """轻量校验单条 Span 字典的必填键、状态枚举与数值类型（对齐 TraceSpan 契约）。"""
    if not isinstance(sp, dict):
        raise TypeError("Span 必须为对象")

    for key in _REQUIRED_SPAN_STR_FIELDS:
        if key not in sp or not isinstance(sp[key], str):
            raise ValueError(f"Span 缺少或非法字段: {key}")

    parent_id = sp.get("parent_id")
    if parent_id is not None and not isinstance(parent_id, str):
        raise TypeError("parent_id 必须为字符串或 null")

    start_time = sp.get("start_time", "")
    if not isinstance(start_time, str):
        raise TypeError("start_time 必须为字符串")

    end_time = sp.get("end_time")
    if end_time is not None and not isinstance(end_time, str):
        raise TypeError("end_time 必须为字符串或 null")

    error_type = sp.get("error_type")
    if error_type is not None and not isinstance(error_type, str):
        raise TypeError("error_type 必须为字符串或 null")

    raw_status = sp.get("status", "ok")
    if not isinstance(raw_status, str) or raw_status not in _VALID_SPAN_STATUSES:
        raise ValueError(f"非法 status: {raw_status!r}")

    latency_ms = (
        _parse_finite_float(sp["latency_ms"], field_name="latency_ms")
        if "latency_ms" in sp
        else 0.0
    )
    tokens_in = (
        _parse_strict_int(sp["tokens_in"], field_name="tokens_in")
        if "tokens_in" in sp
        else 0
    )
    tokens_out = (
        _parse_strict_int(sp["tokens_out"], field_name="tokens_out")
        if "tokens_out" in sp
        else 0
    )

    if "status_code" in sp and sp["status_code"] is not None:
        raw_code = sp["status_code"]
        if isinstance(raw_code, bool) or not isinstance(raw_code, int):
            raise ValueError("status_code 必须为整数")

    if "attributes" in sp:
        attrs = sp["attributes"]
        if not isinstance(attrs, dict):
            raise TypeError("attributes 必须为对象")
        _assert_finite_json_value(attrs)
    else:
        attrs = {}

    return {
        "trace_id": sp["trace_id"],
        "span_id": sp["span_id"],
        "parent_id": parent_id,
        "name": sp["name"],
        "component": sp["component"],
        "start_time": start_time,
        "end_time": end_time,
        "latency_ms": latency_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "status": raw_status,
        "error_type": error_type,
        "attributes": attrs,
    }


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


def _parse_iso(ts: Any) -> float | None:
    if not isinstance(ts, str) or not ts:
        return None
    try:
        val = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000.0
    except Exception:  # noqa: BLE001
        return None
    return val if math.isfinite(val) else None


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
                    "latency_ms": _parse_finite_float(
                        sp.get("latency_ms", 0.0),
                        field_name="latency_ms",
                        allow_none=True,
                    ),
                    "offset_ms": _parse_finite_float(
                        sp.get("offset_ms", 0.0),
                        field_name="offset_ms",
                        allow_none=True,
                    ),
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
                    page_start = _parse_strict_int(
                        sn.get("page_start", 1),
                        field_name="page_start",
                        default=1,
                        allow_none=True,
                    )
                    page_end = _parse_strict_int(
                        sn.get("page_end", 1),
                        field_name="page_end",
                        default=1,
                        allow_none=True,
                    )
                    raw_score = (
                        sn.get("rerank_score")
                        if sn.get("rerank_score") is not None
                        else sn.get("score", sn.get("rrf_score", 0.0))
                    )
                    score = _parse_finite_float(
                        raw_score,
                        field_name="score",
                        default=0.0,
                        allow_none=True,
                    )
                    snippets_by_id[cid] = {
                        "chunk_id": cid,
                        "source_file": str(sn.get("source_file", "")),
                        "page_start": page_start or 1,
                        "page_end": page_end or 1,
                        "section": str(sn.get("section", "")),
                        "score": round(score, 4),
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
            raw_spans = TraceRecorder.load_trace_dicts_from_path(tid, path)
            if not raw_spans:
                continue
            spans = [_validate_span_dict(s) for s in raw_spans]
            root = next((s for s in spans if s["parent_id"] is None), spans[0])
            overall_status = _derive_overall_status({s["status"] for s in spans})
            if st_filter and overall_status != st_filter:
                continue

            root_name = sanitize_trace_string(root["name"])
            root_comp = root["component"]
            if (
                q_low
                and q_low not in tid.lower()
                and q_low not in root_name.lower()
                and q_low not in root_comp.lower()
            ):
                continue

            tool_count = 0
            cit_set: set[str] = set()
            max_lat = 0.0
            tokens_in = 0
            tokens_out = 0
            for s in spans:
                if s["component"] == "mcp_tool" or s["name"].startswith("mcp:"):
                    tool_count += 1
                raw_c = s["attributes"].get("citations")
                if isinstance(raw_c, list):
                    for c in raw_c:
                        cs = str(c).strip()
                        if cs:
                            cit_set.add(cs)
                lat = s["latency_ms"]
                if lat > max_lat:
                    max_lat = lat
                tokens_in += s["tokens_in"]
                tokens_out += s["tokens_out"]

            root_attrs = root["attributes"]
            item = {
                "trace_id": tid,
                "format": path.suffix.lstrip(".").lower(),
                "root_name": root_name,
                "component": root_comp,
                "start_time": spans[0]["start_time"],
                "total_latency_ms": round(max_lat, 2),
                "span_count": len(spans),
                "tool_count": tool_count,
                "citation_count": len(cit_set),
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "status": overall_status,
                "mode": sanitize_trace_string(str(root_attrs.get("mode", "replay"))),
            }
        except Exception:  # noqa: BLE001
            continue
        items.append(item)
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

    try:
        spans = [_validate_span_dict(s) for s in raw_spans]
        ordered = sorted(spans, key=lambda s: s["start_time"])
        depths = _compute_span_depths(ordered)
        start_ts_list = [_parse_iso(s["start_time"]) for s in ordered]
        valid_starts = [t for t in start_ts_list if t is not None]
        min_start = min(valid_starts) if valid_starts else 0.0

        span_dicts: list[dict[str, Any]] = []
        max_end_offset = 0.0
        statuses: set[str] = set()
        total_tokens_in = 0
        total_tokens_out = 0
        for sp, st_ms in zip(ordered, start_ts_list, strict=True):
            latency_ms = sp["latency_ms"]
            offset_ms = round(max(0.0, (st_ms - min_start) if st_ms is not None else 0.0), 2)
            end_offset = round(offset_ms + latency_ms, 2)
            if not math.isfinite(offset_ms) or not math.isfinite(end_offset):
                raise ValueError("Span 时间偏移溢出")
            if end_offset > max_end_offset:
                max_end_offset = end_offset
            st_val = sp["status"]
            statuses.add(st_val)
            t_in = sp["tokens_in"]
            t_out = sp["tokens_out"]
            total_tokens_in += t_in
            total_tokens_out += t_out
            err_type = sp["error_type"]
            span_id = sp["span_id"]
            span_dicts.append(
                {
                    "trace_id": sp["trace_id"] or trace_id,
                    "span_id": span_id,
                    "parent_id": sp["parent_id"],
                    "name": sanitize_trace_string(sp["name"]),
                    "component": sp["component"],
                    "start_time": sp["start_time"],
                    "end_time": sp["end_time"],
                    "latency_ms": latency_ms,
                    "tokens_in": t_in,
                    "tokens_out": t_out,
                    "status": st_val,
                    "error_type": sanitize_trace_string(err_type) if err_type else None,
                    "attributes": sanitize_trace_value(sp["attributes"]),
                    "offset_ms": offset_ms,
                    "end_offset_ms": end_offset,
                    "depth": depths.get(span_id, 0),
                }
            )

        root = next((s for s in ordered if s["parent_id"] is None), ordered[0])
        root_attrs = root["attributes"]
        tool_calls, citations, evidence_snippets = _extract_replay_artifacts(span_dicts)
        total_duration_ms = round(max(max_end_offset, 1.0), 2)
        if not math.isfinite(total_duration_ms):
            raise ValueError("total_duration_ms 溢出")
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Trace 字段校验失败: {type(exc).__name__}",
        ) from exc

    return {
        "trace_id": trace_id,
        "root_name": sanitize_trace_string(root["name"]),
        "component": root["component"],
        "status": _derive_overall_status(statuses),
        "mode": sanitize_trace_string(str(root_attrs.get("mode", "replay"))),
        "start_time": ordered[0]["start_time"],
        "span_count": len(span_dicts),
        "total_duration_ms": total_duration_ms,
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "spans": span_dicts,
        "tool_calls": tool_calls,
        "citations": citations,
        "evidence_snippets": evidence_snippets,
    }
