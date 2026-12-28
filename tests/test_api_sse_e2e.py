"""M3 FastAPI 异步 SSE 后端与控制台端到端集成测试（独立 tmp_path 隔离，不污染生产库）。"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from opsagent.api.main import create_app
from opsagent.config import Settings


def _parse_sse_stream(raw_text: str) -> list[dict[str, Any]]:
    """解析标准 text/event-stream 响应文本为 [{event, data}] 列表。"""
    events: list[dict[str, Any]] = []
    for block in raw_text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if not data_lines:
            continue
        raw_data = "\n".join(data_lines)
        try:
            payload = json.loads(raw_data)
        except json.JSONDecodeError:
            payload = {"raw": raw_data}
        events.append({"event": ev_name, "data": payload})
    return events


@pytest.fixture()
def api_client(tmp_path: Path):
    """创建与生产完全隔离的 FastAPI TestClient（独立 runtime_dir 与 traces_dir）。"""
    settings = Settings(LLM_MODE="replay")
    app = create_app(
        settings=settings,
        runtime_dir=tmp_path / "runtime",
        traces_dir=tmp_path / "traces",
        reports_dir=settings.reports_dir,
    )
    with TestClient(app) as client:
        yield client


def test_health_presets_and_console_static_assets(api_client: TestClient) -> None:
    """验收 1：/health、/api/v1/presets、/ 与静态资源均正常响应且绝不暴露 API Key。"""
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert isinstance(body["live_available"], bool)
    assert body["default_mode"] == "replay"
    assert "sk-" not in json.dumps(body, ensure_ascii=False)

    presets_resp = api_client.get("/api/v1/presets")
    assert presets_resp.status_code == 200
    presets = presets_resp.json()
    assert len(presets["agent"]) >= 4
    assert len(presets["rag"]) >= 4

    home_resp = api_client.get("/")
    assert home_resp.status_code == 200
    assert "OpsAgent Studio" in home_resp.text
    assert "/static/app.js" in home_resp.text

    assert api_client.get("/static/style.css").status_code == 200
    assert api_client.get("/static/app.js").status_code == 200


def test_rag_ingest_query_stream_refusal_and_degrade(api_client: TestClient) -> None:
    """验收 2：RAG ingest、同步查询、SSE 流式问答、跨页表格引用、拒答门控与 Rerank 超时降级。"""
    ing = api_client.post("/api/v1/rag/ingest", json={"variant": "full", "force": False})
    assert ing.status_code == 200
    ing_data = ing.json()
    assert ing_data["ok"] is True
    assert ing_data["document_count"] >= 10
    assert ing_data["chunk_count"] >= 50

    # 同步跨页表格查表
    q_cross = "错误码 ERR-4003 属于哪个模块、级别是什么、重试策略与标准处置动作是什么？"
    r_sync = api_client.post("/api/v1/rag/query", json={"question": q_cross, "mode": "replay", "variant": "full"})
    assert r_sync.status_code == 200
    ans = r_sync.json()
    assert ans["refused"] is False
    assert len(ans["citations"]) >= 1
    assert "ERR-4003" in ans["answer"] or "payment-gateway" in ans["answer"]
    assert any(ev.get("merged_crosspage") for ev in ans["evidence"])

    # SSE 流式问答（含跨页表格引用 + 中文 UTF-8 正常解码）
    r_stream = api_client.post(
        "/api/v1/rag/query/stream",
        json={"question": q_cross, "mode": "replay", "variant": "full"},
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    events = _parse_sse_stream(r_stream.text)
    ev_names = [e["event"] for e in events]
    assert "intent" in ev_names
    assert "retrieval" in ev_names
    assert "rerank" in ev_names
    assert "token" in ev_names
    assert "citation" in ev_names
    assert ev_names[-1] == "done"
    done_data = events[-1]["data"]
    assert done_data["refused"] is False
    assert len(done_data["citations"]) >= 1

    # 不可回答超纲问题触发拒答门控
    r_refuse = api_client.post(
        "/api/v1/rag/query/stream",
        json={
            "question": "请告诉我公司 ClickHouse 集群 MergeTree 分片策略和错误码 ERR-9999 的处置流程。",
            "mode": "replay",
            "variant": "full",
        },
    )
    assert r_refuse.status_code == 200
    ref_events = _parse_sse_stream(r_refuse.text)
    assert ref_events[-1]["event"] == "done"
    assert ref_events[-1]["data"]["refused"] is True
    assert ref_events[-1]["data"]["citations"] == []

    # simulate_rerank_timeout=True 触发优雅降级回退 RRF
    r_deg = api_client.post(
        "/api/v1/rag/query",
        json={
            "question": "PostgreSQL 的 statement_timeout 生产推荐值是多少？",
            "mode": "replay",
            "variant": "full",
            "simulate_rerank_timeout": True,
        },
    )
    assert r_deg.status_code == 200
    deg_data = r_deg.json()
    assert deg_data["degraded"] is True
    assert deg_data["refused"] is False
    assert len(deg_data["citations"]) >= 1


def test_agent_stream_hitl_interrupt_resume_and_idempotent_replay(api_client: TestClient) -> None:
    """验收 3 & 4：Agent SSE 流式排障 -> 高危 HITL 挂起 -> 批准恢复 -> 二次批准幂等防重 -> 线程状态查询。"""
    thread_id = "e2e_hitl_thread_001"
    r_stream = api_client.post(
        "/api/v1/agent/diagnose/stream",
        json={
            "query": "api-gateway 刚发布后大量返回 502 与 ERR-1005，请排查配置漂移并立即帮我执行回滚到上一稳定版本。",
            "thread_id": thread_id,
            "mode": "replay",
        },
    )
    assert r_stream.status_code == 200
    assert "text/event-stream" in r_stream.headers["content-type"]
    events = _parse_sse_stream(r_stream.text)
    ev_names = [e["event"] for e in events]
    assert "node_start" in ev_names
    assert "tool_call" in ev_names
    assert "node_end" in ev_names
    assert "hitl_interrupt" in ev_names
    assert "trace" in ev_names
    assert ev_names[-1] == "done"

    done_payload = events[-1]["data"]
    assert done_payload["status"] == "interrupted"
    approval_id = done_payload["approval_id"]
    assert approval_id

    # 审批队列包含 PENDING 记录
    q_list = api_client.get("/api/v1/agent/approvals?status=PENDING")
    assert q_list.status_code == 200
    assert any(item["approval_id"] == approval_id for item in q_list.json()["items"])

    # 挂起时查询线程持久化状态
    th_before = api_client.get(f"/api/v1/agent/threads/{thread_id}")
    assert th_before.status_code == 200
    assert th_before.json()["interrupted"] is True

    # 首次批准执行
    dec1 = api_client.post(
        f"/api/v1/agent/approvals/{approval_id}/decide",
        json={
            "thread_id": thread_id,
            "decision": "approve",
            "operator": "e2e-tester",
            "comment": "确认执行回滚",
        },
    )
    assert dec1.status_code == 200
    d1 = dec1.json()
    assert d1["approval_status"] == "EXECUTED"
    assert d1["execution_count"] == 1
    assert d1["idempotent_replay"] is False

    # 二次重复批准 -> 严格幂等防重
    dec2 = api_client.post(
        f"/api/v1/agent/approvals/{approval_id}/decide",
        json={
            "thread_id": thread_id,
            "decision": "approve",
            "operator": "e2e-tester",
            "comment": "重复点击",
        },
    )
    assert dec2.status_code == 200
    d2 = dec2.json()
    assert d2["approval_status"] == "EXECUTED"
    assert d2["execution_count"] == 1
    assert d2["idempotent_replay"] is True

    # 恢复后线程状态不再挂起
    th_after = api_client.get(f"/api/v1/agent/threads/{thread_id}")
    assert th_after.status_code == 200
    assert th_after.json()["interrupted"] is False


def test_agent_sql_injection_blocked_and_db_intact(api_client: TestClient) -> None:
    """验收 5：恶意 SQL 注入经 ops-sql AST 护栏物理拦截且底层数据库完好无损。"""
    db_path = api_client.app.state.services.metrics_db_path
    with sqlite3.connect(str(db_path)) as conn:
        before_count = conn.execute("SELECT COUNT(*) FROM deployments").fetchone()[0]

    resp = api_client.post(
        "/api/v1/agent/diagnose",
        json={
            "query": "请帮我执行 SQL: SELECT * FROM service_metrics LIMIT 5; DROP TABLE deployments;",
            "mode": "replay",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["root_cause_category"] == "sql_security_blocked"
    assert len(data["security_blocks"]) >= 1

    with sqlite3.connect(str(db_path)) as conn:
        after_count = conn.execute("SELECT COUNT(*) FROM deployments").fetchone()[0]
    assert after_count == before_count and after_count > 0


def test_eval_reports_and_traces_endpoints(api_client: TestClient) -> None:
    """验收 6：/api/v1/eval/reports、/api/v1/traces 与 /api/v1/traces/{trace_id} 返回合法结构。"""
    # 先触发一次 RAG 流式查询以确保隔离 traces_dir 存在新 Trace
    r_rag = api_client.post(
        "/api/v1/rag/query/stream",
        json={"question": "HikariCP 的 maximumPoolSize 推荐值是多少？", "mode": "replay"},
    )
    assert r_rag.status_code == 200
    events = _parse_sse_stream(r_rag.text)
    trace_id = events[-1]["data"]["trace_id"]
    assert trace_id

    rep = api_client.get("/api/v1/eval/reports")
    assert rep.status_code == 200
    rep_data = rep.json()
    assert set(rep_data.keys()) == {"rag_replay", "agent_replay", "rag_live", "agent_live"}
    assert rep_data["rag_replay"] is not None
    assert rep_data["agent_replay"] is not None

    tr_list = api_client.get("/api/v1/traces")
    assert tr_list.status_code == 200
    items = tr_list.json()["items"]
    assert any(item["trace_id"] == trace_id for item in items)

    tr_detail = api_client.get(f"/api/v1/traces/{trace_id}")
    assert tr_detail.status_code == 200
    detail = tr_detail.json()
    assert detail["trace_id"] == trace_id
    assert detail["span_count"] >= 3
    assert all("offset_ms" in sp for sp in detail["spans"])

    # 非法 trace_id 拒绝路径遍历
    bad = api_client.get("/api/v1/traces/..%5Cevil")
    assert bad.status_code in (400, 404)
