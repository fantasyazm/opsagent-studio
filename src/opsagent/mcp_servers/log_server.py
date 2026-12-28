"""官方 MCP Server (`ops-logs`)：结构化故障日志检索与错误分布聚合。

独立运行方式：
    python -X utf8 -m opsagent.mcp_servers.log_server
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from opsagent.config import get_settings
from opsagent.mcp_servers import FastMCP

mcp = FastMCP("ops-logs")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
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
            rec_lvl = str(rec.get("level", "")).upper()
            rec_code = str(rec.get("error_code", "")).upper()
            rec_msg = str(rec.get("message", ""))

            if svc_filter and svc_filter not in rec_svc.lower():
                continue
            if level_set and rec_lvl not in level_set:
                continue
            if code_filter and code_filter != rec_code:
                continue
            if kw_filter:
                haystack = f"{rec_svc} {rec_code} {rec_msg} {rec.get('host', '')}".lower()
                if kw_filter not in haystack:
                    continue

            total_matched += 1
            service_counts[rec_svc] += 1
            level_counts[rec_lvl] += 1
            if rec_code and rec_code != "OK":
                error_counts[rec_code] += 1
            lat = float(rec.get("latency_ms", 0.0) or 0.0)
            latencies.append(lat)

            ts = str(rec.get("timestamp", ""))
            if first_ts is None or (ts and ts < first_ts):
                first_ts = ts
            if last_ts is None or (ts and ts > last_ts):
                last_ts = ts

            if rec_code != "OK" or rec_lvl in {"ERROR", "FATAL", "WARN"}:
                if len(abnormal_samples) < safe_limit:
                    abnormal_samples.append(rec)
            else:
                if len(normal_samples) < safe_limit:
                    normal_samples.append(rec)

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
