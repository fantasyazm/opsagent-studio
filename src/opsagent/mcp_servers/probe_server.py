"""官方 MCP Server (`ops-probe`)：服务健康探活、拓扑/发布漂移快照与受控高危修复执行器。

独立运行方式：
    python -X utf8 -m opsagent.mcp_servers.probe_server
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import get_settings
from opsagent.mcp_servers import FastMCP
from opsagent.ops_agent.approval_store import ApprovalStore

mcp = FastMCP("ops-probe")

HIGH_RISK_ACTIONS: frozenset[str] = frozenset(
    {
        "restart_service",
        "rollback_release",
        "flush_redis_key",
        "scale_replicas",
        "update_rate_limit",
        "purge_queue",
    }
)


def probe_service_status_impl(
    service: str,
    *,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """探测目标微服务健康态、峰值指标异常、上下游拓扑依赖、慢 SQL 与近期发布漂移。"""
    settings = get_settings()
    target_db = db_path or settings.metrics_db_path
    svc = service.strip().lower()
    if not svc:
        return {"ok": False, "error": "service 参数不能为空。"}
    if not target_db.exists():
        return {"ok": False, "error": f"监控指标库不存在: {target_db.name}"}

    ro_uri = f"{target_db.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    try:
        latest = conn.execute(
            """
            SELECT ts, cpu_pct, mem_pct, gc_pause_ms, db_pool_active, db_pool_max,
                   http_5xx_rate, p99_latency_ms, qps
            FROM service_metrics
            WHERE service = ?
            ORDER BY ts DESC
            LIMIT 1
            """,
            (svc,),
        ).fetchone()

        peak = conn.execute(
            """
            SELECT
                ROUND(MAX(cpu_pct), 2) AS max_cpu_pct,
                ROUND(MAX(mem_pct), 2) AS max_mem_pct,
                ROUND(MAX(gc_pause_ms), 2) AS max_gc_pause_ms,
                MAX(db_pool_active) AS max_db_pool_active,
                MAX(db_pool_max) AS db_pool_max,
                ROUND(MAX(http_5xx_rate), 4) AS max_http_5xx_rate,
                ROUND(MAX(p99_latency_ms), 2) AS max_p99_latency_ms,
                ROUND(MAX(qps), 2) AS max_qps,
                COUNT(*) AS sample_count
            FROM service_metrics
            WHERE service = ?
            """,
            (svc,),
        ).fetchone()

        anomaly_window = conn.execute(
            """
            SELECT ts, cpu_pct, mem_pct, db_pool_active, db_pool_max, http_5xx_rate, p99_latency_ms, qps
            FROM service_metrics
            WHERE service = ?
              AND (http_5xx_rate >= 0.02 OR p99_latency_ms >= 800 OR mem_pct >= 85
                   OR (db_pool_max > 0 AND CAST(db_pool_active AS REAL) / db_pool_max >= 0.85))
            ORDER BY http_5xx_rate DESC, p99_latency_ms DESC
            LIMIT 5
            """,
            (svc,),
        ).fetchall()

        upstreams = [
            dict(r)
            for r in conn.execute(
                "SELECT upstream_service, protocol, timeout_ms, is_critical FROM service_topology WHERE downstream_service = ?",
                (svc,),
            ).fetchall()
        ]
        downstreams = [
            dict(r)
            for r in conn.execute(
                "SELECT downstream_service, protocol, timeout_ms, is_critical FROM service_topology WHERE upstream_service = ?",
                (svc,),
            ).fetchall()
        ]
        deployments = [
            dict(r)
            for r in conn.execute(
                "SELECT deployed_at, version, prev_version, operator, change_summary, status FROM deployments WHERE service = ? ORDER BY deployed_at DESC LIMIT 5",
                (svc,),
            ).fetchall()
        ]
        slow_queries = [
            dict(r)
            for r in conn.execute(
                "SELECT ts, db_name, query_fingerprint, exec_time_ms, rows_examined, lock_wait_ms FROM slow_queries WHERE service = ? ORDER BY exec_time_ms DESC LIMIT 5",
                (svc,),
            ).fetchall()
        ]
    finally:
        conn.close()

    if latest is None:
        return {
            "ok": False,
            "service": svc,
            "error": f"未在监控指标库中找到服务 `{svc}` 的观测记录。",
        }

    peak_dict = dict(peak) if peak is not None else {}
    anomalies: list[str] = []
    max_5xx = float(peak_dict.get("max_http_5xx_rate") or 0.0)
    max_p99 = float(peak_dict.get("max_p99_latency_ms") or 0.0)
    max_mem = float(peak_dict.get("max_mem_pct") or 0.0)
    max_pool_active = int(peak_dict.get("max_db_pool_active") or 0)
    pool_max = int(peak_dict.get("db_pool_max") or 0)

    if max_5xx >= 0.05:
        anomalies.append(f"5xx 错误率峰值达 {max_5xx * 100:.1f}%")
    if max_p99 >= 1000:
        anomalies.append(f"P99 延迟峰值达 {max_p99:.1f}ms")
    if max_mem >= 90:
        anomalies.append(f"容器内存使用率峰值达 {max_mem:.1f}%（存在 OOM 风险）")
    if pool_max > 0 and max_pool_active / pool_max >= 0.9:
        anomalies.append(f"数据库连接池活跃数峰值 {max_pool_active}/{pool_max}（连接池耗尽）")
    if any(d.get("status") == "DRIFT_DETECTED" for d in deployments):
        anomalies.append("检测到近期配置/路由发布漂移（DRIFT_DETECTED）")
    if slow_queries:
        top_sq = slow_queries[0]
        anomalies.append(
            f"存在慢 SQL（耗时 {top_sq['exec_time_ms']}ms，扫描 {top_sq['rows_examined']} 行，锁等待 {top_sq['lock_wait_ms']}ms）"
        )

    health = "HEALTHY"
    if max_5xx >= 0.1 or max_mem >= 95 or (pool_max > 0 and max_pool_active >= pool_max) or any(
        d.get("status") == "DRIFT_DETECTED" for d in deployments
    ):
        health = "CRITICAL"
    elif anomalies:
        health = "DEGRADED"

    return {
        "ok": True,
        "service": svc,
        "health_status": health,
        "anomalies": anomalies,
        "latest_metrics": dict(latest),
        "peak_metrics": peak_dict,
        "anomaly_windows": [dict(r) for r in anomaly_window],
        "topology": {
            "upstreams": upstreams,
            "downstreams": downstreams,
        },
        "recent_deployments": deployments,
        "slow_queries": slow_queries,
    }


def execute_remediation_action_impl(
    action: str,
    service: str,
    params: dict[str, Any] | None,
    approval_id: str,
    *,
    approval_store: ApprovalStore | None = None,
) -> dict[str, Any]:
    """受控修复模拟执行器：强制校验 ApprovalStore 的 APPROVED 状态并执行幂等防重。"""
    if not approval_id or not approval_id.strip():
        return {
            "ok": False,
            "executed": False,
            "error": "缺少 approval_id，高危修复动作严禁绕过 HITL 审批直接执行。",
        }

    store = approval_store or ApprovalStore()
    record = store.get(approval_id)
    if record is None:
        return {
            "ok": False,
            "executed": False,
            "approval_id": approval_id,
            "error": f"审批单 {approval_id} 不存在，拒绝执行修复动作。",
        }

    if record["action"] != action or record["target_service"] != service:
        return {
            "ok": False,
            "executed": False,
            "approval_id": approval_id,
            "error": (
                f"审批单参数不匹配：审批单授权 {record['action']}@{record['target_service']}，"
                f"请求执行 {action}@{service}，已拒绝。"
            ),
        }

    def _simulate_remediation(rec: dict[str, Any]) -> dict[str, Any]:
        act = rec["action"]
        svc = rec["target_service"]
        prm = dict(params or rec.get("params") or {})
        ts = datetime.now(timezone.utc).isoformat()
        effects = {
            "restart_service": f"已完成服务 {svc} 滚动重启（保持 PDB 最小可用副本，健康探针全部就绪）。",
            "rollback_release": (
                f"已将服务 {svc} 从 {prm.get('from_version', 'current')} 安全回滚至 "
                f"{prm.get('target_version', prm.get('prev_version', 'previous_stable'))}，路由快照校验一致。"
            ),
            "flush_redis_key": (
                f"已通过安全异步 UNLINK 刷新热点键 `{prm.get('key', 'sku:hot:9001')}` 并启用本地二级缓存兜底。"
            ),
            "scale_replicas": (
                f"已将服务 {svc} 副本数扩容至 {prm.get('replicas', 6)}，所有新 Pod 已通过 readinessProbe。"
            ),
            "update_rate_limit": (
                f"已灰度下发服务 {svc} 限流阈值配置（burst={prm.get('burst', 1500)} req/s），后端压力回落。"
            ),
            "purge_queue": (
                f"已将服务 {svc} 毒丸异常消息隔离转入死信队列 `{prm.get('dlq', 'notification-dlq')}` 并恢复主分区消费。"
            ),
        }
        return {
            "action": act,
            "service": svc,
            "params": prm,
            "executed_at": ts,
            "simulation_mode": True,
            "summary": effects.get(act, f"已对服务 {svc} 执行受控修复动作 {act}。"),
        }

    try:
        outcome = store.execute_idempotent(approval_id, _simulate_remediation)
    except (KeyError, PermissionError) as exc:
        return {
            "ok": False,
            "executed": False,
            "approval_id": approval_id,
            "status": record["status"],
            "execution_count": record["execution_count"],
            "error": str(exc),
        }

    return {
        "ok": True,
        "executed": True,
        "approval_id": approval_id,
        "status": outcome["status"],
        "execution_count": outcome["execution_count"],
        "idempotent_replay": outcome["idempotent_replay"],
        "result": outcome["execution_result"],
    }


@mcp.tool()
def probe_service_status(service: str) -> dict[str, Any]:
    """探测指定微服务的健康态、异常指标峰值、上下游拓扑依赖与近期发布变更。"""
    return probe_service_status_impl(service)


@mcp.tool()
def execute_remediation_action(
    action: str,
    service: str,
    params: dict[str, Any],
    approval_id: str,
) -> dict[str, Any]:
    """执行受控高危修复模拟动作（必须携带已批准的 approval_id，严格幂等防重）。"""
    return execute_remediation_action_impl(
        action=action,
        service=service,
        params=params,
        approval_id=approval_id,
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
