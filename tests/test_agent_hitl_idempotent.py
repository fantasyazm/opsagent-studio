"""M2 单元测试与集成测试：LangGraph HITL interrupt() 跨实例断点恢复、幂等防重、拒绝路径、4 重熔断器与 SSE 流。"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from opsagent.config import Settings
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.mcp_servers.probe_server import execute_remediation_action_impl
from opsagent.ops_agent.approval_store import ApprovalStore, compute_approval_id
from opsagent.ops_agent.graph import OpsAgentRunner, ThreadConflictError
from opsagent.sandbox_seed import seed_all


@pytest.fixture(scope="module", autouse=True)
def ensure_sandbox_seeded() -> None:
    cfg = Settings(LLM_MODE="replay")
    if not cfg.metrics_db_path.exists() or not (cfg.logs_dir / "app_incidents.jsonl").exists():
        seed_all(cfg)


def test_hitl_interrupt_cross_instance_resume_and_idempotent_replay(tmp_path: Path) -> None:
    """核心验证：高危操作 interrupt() 挂起 -> 销毁并重建 OpsAgentRunner 跨实例恢复 -> 重复审批幂等防重。"""
    ckpt_db = tmp_path / "ops_checkpoints.db"
    appr_db = tmp_path / "ops_approvals.db"
    thread_id = "thr_cross_instance_01"

    # 1) 实例 1 触发高危回滚请求 -> 真实 LangGraph interrupt() 挂起
    runner1 = OpsAgentRunner(db_path=ckpt_db, approval_db_path=appr_db, persist_traces=False)
    try:
        res1 = runner1.diagnose(
            "api-gateway 发布 v4.8.3 后报大量 502 和 ERR-1005，请立即回滚版本至 v4.8.2。",
            thread_id=thread_id,
        )
        assert res1["status"] == "interrupted"
        assert res1["requires_approval"] is True
        approval_id = res1["approval_id"]
        assert approval_id
        assert res1["approval_request"]["action"] == "rollback_release"
        assert res1["approval_request"]["service"] == "api-gateway"

        # 挂起期间严禁执行，execution_count 必须为 0
        pending_rec = runner1.approval_store.get(approval_id)
        assert pending_rec is not None
        assert pending_rec["status"] == "PENDING"
        assert pending_rec["execution_count"] == 0

        # 未批准直接尝试调用修复工具必须被拒绝
        unauth = execute_remediation_action_impl(
            action="rollback_release",
            service="api-gateway",
            params=pending_rec["params"],
            approval_id=approval_id,
            approval_store=runner1.approval_store,
        )
        assert unauth["ok"] is False
        assert unauth["executed"] is False
    finally:
        # 销毁实例 1
        runner1.close()
        del runner1

    # 2) 重新实例化连接同一 SqliteSaver 的实例 2 -> 从持久化断点恢复并批准执行
    runner2 = OpsAgentRunner(db_path=ckpt_db, approval_db_path=appr_db, persist_traces=False)
    try:
        state_before = runner2.get_thread_state(thread_id)
        assert state_before["found"] is True
        assert state_before["interrupted"] is True

        res2 = runner2.resume_approval(
            thread_id=thread_id,
            approval_id=approval_id,
            decision="approve",
            operator="sre-oncall",
            comment="确认路由漂移，批准回滚",
        )
        assert res2["status"] == "completed"
        assert res2["approval_status"] == "EXECUTED"
        assert res2["execution_count"] == 1
        assert res2["idempotent_replay"] is False
        assert res2["execution_result"]["executed"] is True

        # 3) 幂等防重测试：同一 approval_id 再次提交批准，严禁重复执行
        res3 = runner2.resume_approval(
            thread_id=thread_id,
            approval_id=approval_id,
            decision="approve",
            operator="sre-oncall",
            comment="重复点击批准按钮",
        )
        assert res3["idempotent_replay"] is True
        assert res3["approval_status"] == "EXECUTED"
        assert res3["execution_count"] == 1

        # 核验数据库真实持久化计数严格等于 1
        final_rec = runner2.approval_store.get(approval_id)
        assert final_rec is not None
        assert final_rec["status"] == "EXECUTED"
        assert final_rec["execution_count"] == 1
    finally:
        runner2.close()


def test_hitl_reject_path_blocks_execution_and_prevents_reapproval(tmp_path: Path) -> None:
    """验证高危操作挂起后选择拒绝：状态变 REJECTED、execution_count=0、且不可再次批准。"""
    ckpt_db = tmp_path / "ckpt_reject.db"
    appr_db = tmp_path / "appr_reject.db"
    thread_id = "thr_reject_01"

    with OpsAgentRunner(db_path=ckpt_db, approval_db_path=appr_db, persist_traces=False) as runner:
        res_intr = runner.diagnose(
            "order-service 出现 ERR-2001 连接池满，请立即重启服务 order-service。",
            thread_id=thread_id,
        )
        assert res_intr["status"] == "interrupted"
        aid = res_intr["approval_id"]

        res_rej = runner.resume_approval(
            thread_id=thread_id,
            approval_id=aid,
            decision="reject",
            operator="sre-lead",
            comment="先查慢 SQL，禁止直接重启",
        )
        assert res_rej["status"] == "completed"
        assert res_rej["approval_status"] == "REJECTED"
        assert res_rej["execution_count"] == 0
        assert res_rej["execution_result"]["executed"] is False

        rec = runner.approval_store.get(aid)
        assert rec is not None
        assert rec["status"] == "REJECTED"
        assert rec["execution_count"] == 0

        # 被 REJECTED 后再次尝试批准必须被状态机拒绝
        with pytest.raises(ValueError, match="REJECTED"):
            runner.resume_approval(
                thread_id=thread_id,
                approval_id=aid,
                decision="approve",
                operator="sre-lead",
            )


def test_circuit_breakers_steps_tools_tokens_and_loop_detection(tmp_path: Path) -> None:
    """验证 4 重熔断保护：步数上限、工具次数上限、Token 预算熔断、连续 2 次相同报错死循环熔断。"""
    ckpt_db = tmp_path / "ckpt_cb.db"
    appr_db = tmp_path / "appr_cb.db"

    with OpsAgentRunner(db_path=ckpt_db, approval_db_path=appr_db, persist_traces=False) as runner:
        # 1) 步数上限熔断
        res_steps = runner.diagnose(
            "order-service 报 ERR-2001，请排查根因。",
            thread_id="thr_cb_steps",
            max_steps=2,
        )
        assert res_steps["circuit_broken"] is True
        assert res_steps["status"] == "circuit_broken"
        assert "max_steps_exceeded" in (res_steps["circuit_break_reason"] or "")

        # 2) 工具调用次数上限熔断
        res_tools = runner.diagnose(
            "inventory-service 报 ERR-3002，请排查根因。",
            thread_id="thr_cb_tools",
            max_tool_calls=1,
        )
        assert res_tools["circuit_broken"] is True
        assert res_tools["status"] == "circuit_broken"
        assert "max_tool_calls_exceeded" in (res_tools["circuit_break_reason"] or "")

        # 3) Token 预算熔断
        res_tok = runner.diagnose(
            "payment-gateway 报 ERR-4003，请排查根因。",
            thread_id="thr_cb_tokens",
            max_token_budget=100,
        )
        assert res_tok["circuit_broken"] is True
        assert res_tok["status"] == "circuit_broken"
        assert "token_budget_exceeded" in (res_tok["circuit_break_reason"] or "")

    # 4) 连续 2 次相同报错工具调用的死循环熔断
    store = ApprovalStore(db_path=tmp_path / "appr_loop.db")
    mgr = MCPToolManager(approval_store=store)
    call_counter = {"n": 0}

    def _always_fail(_args: dict) -> dict:
        call_counter["n"] += 1
        return {"ok": False, "error": "Simulated downstream log storage timeout"}

    mgr.register_override("search_logs", _always_fail)
    with OpsAgentRunner(
        db_path=tmp_path / "ckpt_loop.db",
        approval_db_path=tmp_path / "appr_loop.db",
        tool_manager=mgr,
        persist_traces=False,
    ) as loop_runner:
        res_loop = loop_runner.diagnose(
            "order-service 报 ERR-2001，请定位根因。",
            thread_id="thr_cb_loop",
            max_steps=8,
        )
        assert res_loop["circuit_broken"] is True
        assert res_loop["status"] == "circuit_broken"
        assert "loop_detected" in (res_loop["circuit_break_reason"] or "")
        assert call_counter["n"] == 2


@pytest.mark.asyncio
async def test_stream_diagnose_emits_structured_sse_events(tmp_path: Path) -> None:
    """验证异步 stream_diagnose 在常规诊断与高危中断两种路径下均输出完整 SSE 事件序列。"""
    with OpsAgentRunner(
        db_path=tmp_path / "ckpt_stream.db",
        approval_db_path=tmp_path / "appr_stream.db",
        persist_traces=False,
    ) as runner:
        events_ok: list[str] = []
        done_payload = None
        async for evt in runner.stream_diagnose(
            "report-worker 报 ERR-5001 OOMKilled，请仅分析根因。",
            thread_id="thr_stream_ok",
        ):
            events_ok.append(evt["event"])
            if evt["event"] == "done":
                done_payload = evt["data"]

        assert "node_start" in events_ok
        assert "tool_call" in events_ok
        assert "node_end" in events_ok
        assert events_ok[-1] == "done"
        assert done_payload is not None
        assert done_payload["root_cause_category"] == "worker_oom_killed"

        events_hitl: list[str] = []
        hitl_payload = None
        async for evt in runner.stream_diagnose(
            "notification-consumer 报 ERR-6002 积压严重，请立即扩容至 12 个副本。",
            thread_id="thr_stream_hitl",
        ):
            events_hitl.append(evt["event"])
            if evt["event"] == "hitl_interrupt":
                hitl_payload = evt["data"]

        assert "hitl_interrupt" in events_hitl
        assert events_hitl[-1] == "done"
        assert hitl_payload is not None
        assert hitl_payload["action"] == "scale_replicas"
        assert hitl_payload["approval_id"]


def test_approval_state_machine_irreversible_and_cross_service_idempotency(tmp_path: Path) -> None:
    """验证 M-1：APPROVED/EXECUTED 禁止逆转为 REJECTED；跨服务审批幂等键严格隔离。"""
    store = ApprovalStore(db_path=tmp_path / "appr_m1.db")

    # 1) 跨服务幂等键隔离（相同 thread_id/action/params 但不同 target_service）
    aid_a = compute_approval_id("thr_x", "restart_service", {"strategy": "rolling"}, target_service="order-service")
    aid_b = compute_approval_id("thr_x", "restart_service", {"strategy": "rolling"}, target_service="api-gateway")
    assert aid_a != aid_b

    rec_a = store.create_or_get_pending(
        thread_id="thr_x",
        action="restart_service",
        target_service="order-service",
        params={"strategy": "rolling"},
        reason="重启 order-service",
    )
    rec_b = store.create_or_get_pending(
        thread_id="thr_x",
        action="restart_service",
        target_service="api-gateway",
        params={"strategy": "rolling"},
        reason="重启 api-gateway",
    )
    assert rec_a["approval_id"] != rec_b["approval_id"]

    # 2) APPROVED -> REJECTED 禁止逆转
    store.approve(rec_a["approval_id"], operator="sre-1", comment="同意")
    with pytest.raises(ValueError, match="APPROVED"):
        store.reject(rec_a["approval_id"], operator="sre-2", comment="反悔")
    assert store.get(rec_a["approval_id"])["status"] == "APPROVED"

    # 3) EXECUTED -> REJECTED 禁止逆转
    store.execute_idempotent(rec_a["approval_id"], lambda _r: {"ok": True})
    with pytest.raises(ValueError, match="EXECUTED"):
        store.reject(rec_a["approval_id"], operator="sre-2", comment="执行后反悔")
    assert store.get(rec_a["approval_id"])["status"] == "EXECUTED"


@pytest.mark.asyncio
async def test_interrupted_thread_reuse_raises_conflict_and_preserves_pending(tmp_path: Path) -> None:
    """验证 M-1：挂起线程复用必须抛出 ThreadConflictError，防止覆写 Checkpointer 遗留孤儿 PENDING 单。"""
    ckpt_db = tmp_path / "ckpt_conflict.db"
    appr_db = tmp_path / "appr_conflict.db"
    tid = "thr_conflict_01"

    with OpsAgentRunner(db_path=ckpt_db, approval_db_path=appr_db, persist_traces=False) as runner:
        res = runner.diagnose(
            "api-gateway 发布后报 502 与 ERR-1005，请立即回滚版本。",
            thread_id=tid,
        )
        assert res["status"] == "interrupted"
        aid = res["approval_id"]

        # 同步 diagnose 复用挂起线程 -> ThreadConflictError
        with pytest.raises(ThreadConflictError):
            runner.diagnose("order-service 报 ERR-2001，仅诊断。", thread_id=tid)

        # 异步 stream_diagnose 复用挂起线程 -> ThreadConflictError
        with pytest.raises(ThreadConflictError):
            async for _ in runner.stream_diagnose("order-service 报 ERR-2001，仅诊断。", thread_id=tid):
                pass

        # 原 PENDING 审批单未被覆盖，仍可正常恢复执行
        resumed = runner.resume_approval(tid, aid, "approve", operator="sre-oncall")
        assert resumed["approval_status"] == "EXECUTED"
        assert resumed["execution_count"] == 1


@pytest.mark.asyncio
async def test_stream_diagnose_does_not_block_event_loop(tmp_path: Path) -> None:
    """验证 M-5：stream_diagnose 通过后台线程卸载图执行，期间事件循环心跳不被阻塞。"""
    store = ApprovalStore(db_path=tmp_path / "appr_async.db")
    mgr = MCPToolManager(approval_store=store)

    def _slow_logs(_args: dict) -> dict:
        time.sleep(0.18)
        return {
            "ok": True,
            "total_matched": 3,
            "error_code_counts": {"ERR-5001": 3},
            "top_error_codes": [{"error_code": "ERR-5001", "count": 3}],
            "p95_latency_ms": 120.0,
            "entries": [],
        }

    mgr.register_override("search_logs", _slow_logs)

    with OpsAgentRunner(
        db_path=tmp_path / "ckpt_async.db",
        approval_db_path=tmp_path / "appr_async.db",
        tool_manager=mgr,
        persist_traces=False,
    ) as runner:
        ticks = 0
        done_flag = False

        async def _heartbeat() -> None:
            nonlocal ticks
            while not done_flag:
                ticks += 1
                await asyncio.sleep(0.02)

        hb_task = asyncio.create_task(_heartbeat())
        try:
            events: list[str] = []
            async for evt in runner.stream_diagnose(
                "report-worker 报 ERR-5001，请仅诊断。",
                thread_id="thr_nonblock_01",
            ):
                events.append(evt["event"])
            assert events[-1] == "done"
        finally:
            done_flag = True
            await hb_task

        assert ticks >= 4, f"事件循环疑似被阻塞，心跳仅推进 {ticks} 次"
