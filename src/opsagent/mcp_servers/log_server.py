"""官方 MCP Server (`ops-logs`)：结构化故障日志检索与错误分布聚合。

独立运行方式：
    python -X utf8 -m opsagent.mcp_servers.log_server
"""

from __future__ import annotations

import json
import threading
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any

from opsagent.config import get_settings
from opsagent.mcp_servers import FastMCP

mcp = FastMCP("ops-logs")

_ABNORMAL_LEVELS: frozenset[str] = frozenset({"ERROR", "FATAL", "WARN"})
_LOG_CACHE_LOCK = threading.Lock()
_LOG_CACHE: OrderedDict[
    tuple[str, int, int],
    tuple[tuple[dict[str, Any], str, str, str, str, str, float, str, bool], ...],
] = OrderedDict()
_LOG_CACHE_MAX_FILES = 2


def _load_parsed_logs(
    path: Path,
) -> tuple[tuple[dict[str, Any], str, str, str, str, str, float, str, bool], ...]:
    """按 (路径, mtime_ns, size) 缓存只读预解析日志记录，文件变更时自动失效重建。"""
    st = path.stat()
    cache_key = (str(path), st.st_mtime_ns, st.st_size)
    with _LOG_CACHE_LOCK:
        cached = _LOG_CACHE.get(cache_key)
        if cached is not None:
            _LOG_CACHE.move_to_end(cache_key)
            return cached

    parsed: list[tuple[dict[str, Any], str, str, str, str, str, float, str, bool]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rec_svc = str(rec.get("service", ""))
            rec_svc_low = rec_svc.lower()
            rec_lvl = str(rec.get("level", "")).upper()
            rec_code = str(rec.get("error_code", "")).upper()
            haystack_low = f"{rec_svc} {rec_code} {rec.get('message', '')} {rec.get('host', '')}".lower()
            lat = float(rec.get("latency_ms", 0.0) or 0.0)
            ts = str(rec.get("timestamp", ""))
            is_abnormal = rec_code != "OK" or rec_lvl in _ABNORMAL_LEVELS
            parsed.append(
                (rec, rec_svc, rec_svc_low, rec_lvl, rec_code, haystack_low, lat, ts, is_abnormal)
            )

    entries = tuple(parsed)
    with _LOG_CACHE_LOCK:
        _LOG_CACHE[cache_key] = entries
        _LOG_CACHE.move_to_end(cache_key)
        while len(_LOG_CACHE) > _LOG_CACHE_MAX_FILES:
            _LOG_CACHE.popitem(last=False)
    return entries


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(float(ordered[idx]), 2)


def search_logs_impl(
    service: str | None = None,
    level: str | None = None,
    error_code: str | None = None,
    keyword: str | None = None,
    limit: int = 30,
    logs_path: Path | None = None,
) -> dict[str, Any]:
    """按服务、日志级别、错误码或关键字检索结构化 JSONL 日志并返回聚合统计。"""
    settings = get_settings()
    path = logs_path or (settings.logs_dir / "app_incidents.jsonl")
    if not path.exists():
        return {
            "ok": False,
            "error": f"日志文件不存在: {path.name}",
            "total_matched": 0,
            "error_code_counts": {},
            "service_counts": {},
            "samples": [],
        }

    safe_limit = min(max(1, int(limit)), 100)
    svc_filter = service.strip().lower() if service else None
    code_filter = error_code.strip().upper() if error_code else None
    kw_filter = keyword.strip().lower() if keyword else None
    level_set = (
        {lv.strip().upper() for lv in level.split(",") if lv.strip()}
        if level
        else None
    )

    total_matched = 0
    error_counts: Counter[str] = Counter()
    service_counts: Counter[str] = Counter()
    level_counts: Counter[str] = Counter()
    latencies: list[float] = []
    first_ts: str | None = None
    last_ts: str | None = None
    abnormal_samples: list[dict[str, Any]] = []
    normal_samples: list[dict[str, Any]] = []

    for rec, rec_svc, rec_svc_low, rec_lvl, rec_code, haystack_low, lat, ts, is_abnormal in _load_parsed_logs(path):
        if svc_filter and svc_filter not in rec_svc_low:
            continue
        if level_set and rec_lvl not in level_set:
            continue
        if code_filter and code_filter != rec_code:
            continue
        if kw_filter and kw_filter not in haystack_low:
            continue

        total_matched += 1
        service_counts[rec_svc] += 1
        level_counts[rec_lvl] += 1
        if rec_code and rec_code != "OK":
            error_counts[rec_code] += 1
        latencies.append(lat)

        if first_ts is None or (ts and ts < first_ts):
            first_ts = ts
        if last_ts is None or (ts and ts > last_ts):
            last_ts = ts

        if is_abnormal:
            if len(abnormal_samples) < safe_limit:
                abnormal_samples.append(dict(rec))
        else:
            if len(normal_samples) < safe_limit:
                normal_samples.append(dict(rec))

    samples = abnormal_samples[:safe_limit]
    if len(samples) < safe_limit:
        samples.extend(normal_samples[: safe_limit - len(samples)])

    top_errors = [
        {"error_code": code, "count": cnt}
        for code, cnt in error_counts.most_common(10)
    ]

    return {
        "ok": True,
        "filters": {
            "service": service,
            "level": level,
            "error_code": error_code,
            "keyword": keyword,
            "limit": safe_limit,
        },
        "total_matched": total_matched,
        "error_event_count": sum(error_counts.values()),
        "top_error_codes": top_errors,
        "error_code_counts": dict(error_counts.most_common(10)),
        "service_counts": dict(service_counts.most_common(10)),
        "level_counts": dict(level_counts),
        "p50_latency_ms": _percentile(latencies, 50),
        "p95_latency_ms": _percentile(latencies, 95),
        "max_latency_ms": round(max(latencies), 2) if latencies else 0.0,
        "time_window": {"first_ts": first_ts, "last_ts": last_ts},
        "samples": samples,
    }


@mcp.tool()
def search_logs(
    service: str | None = None,
    level: str | None = None,
    error_code: str | None = None,
    keyword: str | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    """检索微服务故障日志并返回错误码分布、P95 延迟与命中日志样例。"""
    return search_logs_impl(
        service=service,
        level=level,
        error_code=error_code,
        keyword=keyword,
        limit=limit,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
