"""官方 LangGraph StateGraph + SqliteSaver 持久化多智能体运行器（供评测与 M3 FastAPI 复用）。"""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
import threading
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from opsagent.config import Settings, get_settings
from opsagent.core.tracing import TraceRecorder
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.ops_agent.approval_store import ApprovalStore
from opsagent.ops_agent.nodes import OpsAgentNodes
from opsagent.ops_agent.state import OpsAgentState


class ThreadConflictError(RuntimeError):
    """当调用方复用已处于挂起/存在未决审批状态的 thread_id 发起新诊断时抛出。"""


def _extract_interrupt_payload(raw_output: dict[str, Any]) -> dict[str, Any] | None:
    """从 LangGraph invoke 返回字典中提取官方 __interrupt__ 载荷。"""
    interrupts = raw_output.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    val = getattr(first, "value", first)
    return dict(val) if isinstance(val, dict) else {"value": val}


class OpsAgentRunner:
    """OpsAgent Studio 多智能体排障主运行器。

    核心能力：
    - 基于官方 LangGraph StateGraph 编排 Supervisor + 4 专家节点 + HITL approval_gate
    - 使用官方 SqliteSaver 持久化 Checkpointer，支持跨进程/跨实例断点恢复
    - 提供同步 diagnose / resume_approval 与异步 SSE stream_diagnose 接口供 M3 FastAPI 直接接入
    """

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        approval_db_path: Path | str | None = None,
        mode: str | None = None,
        settings: Settings | None = None,
        tool_manager: MCPToolManager | None = None,
        traces_dir: Path | None = None,
        persist_traces: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.mode = mode or self.settings.llm_mode
        self.traces_dir = Path(traces_dir) if traces_dir is not None else self.settings.traces_dir
        self.persist_traces = persist_traces

        if db_path is not None:
            self.db_path = Path(db_path)
            default_approval_db = self.db_path.with_name("ops_approvals.db")
        else:
            self.db_path = self.settings.runtime_dir / "ops_checkpoints.db"
            default_approval_db = self.settings.runtime_dir / "ops_approvals.db"

        self.approval_db_path = Path(approval_db_path) if approval_db_path is not None else default_approval_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.approval_db_path.parent.mkdir(parents=True, exist_ok=True)

        self.approval_store = ApprovalStore(db_path=self.approval_db_path, settings=self.settings)
        self.tool_manager = tool_manager or MCPToolManager(
            settings=self.settings,
            approval_store=self.approval_store,
        )
        # 确保外部传入的 tool_manager 共享同一 approval_store（当未单独指定时）
        if tool_manager is not None and approval_db_path is not None:
            self.tool_manager.approval_store = self.approval_store

        self._tracers: dict[str, TraceRecorder] = {}
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False, timeout=10.0)
        try:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
        except sqlite3.Error:
            pass
        self.checkpointer = SqliteSaver(self._conn)
        self.checkpointer.setup()

        self.nodes = OpsAgentNodes(
            tool_manager=self.tool_manager,
            approval_store=self.approval_store,
            tracer_getter=self._tracers.get,
            settings=self.settings,
        )
        self.app = self._compile_graph()

    def _compile_graph(self) -> Any:
        builder: StateGraph = StateGraph(OpsAgentState)
        builder.add_node("supervisor", self.nodes.supervisor)
        builder.add_node("log_analyst", self.nodes.log_analyst)
        builder.add_node("metric_diagnostician", self.nodes.metric_diagnostician)
        builder.add_node("runbook_retriever", self.nodes.runbook_retriever)
        builder.add_node("remediation_planner", self.nodes.remediation_planner)
        builder.add_node("approval_gate", self.nodes.approval_gate)
        builder.add_node("finalize", self.nodes.finalize)

        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            lambda st: st.get("next_node", "finalize"),
            {
                "log_analyst": "log_analyst",
                "metric_diagnostician": "metric_diagnostician",
                "runbook_retriever": "runbook_retriever",
                "remediation_planner": "remediation_planner",
                "approval_gate": "approval_gate",
                "finalize": "finalize",
            },
        )
        builder.add_edge("log_analyst", "supervisor")
        builder.add_edge("metric_diagnostician", "supervisor")
        builder.add_edge("runbook_retriever", "supervisor")
        builder.add_edge("remediation_planner", "supervisor")
        builder.add_edge("approval_gate", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile(checkpointer=self.checkpointer)

    def close(self) -> None:
        """安全关闭 SQLite Checkpointer 连接。"""
        with contextlib.suppress(Exception):
            self._conn.close()

    def __enter__(self) -> OpsAgentRunner:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _build_initial_state(
        self,
        *,
        query: str,
        thread_id: str,
        trace_id: str,
        mode: str,
        max_steps: int | None,
        max_tool_calls: int | None,
        max_token_budget: int | None,
    ) -> OpsAgentState:
        return {
            "thread_id": thread_id,
            "trace_id": trace_id,
            "query": query,
            "mode": mode,
            "next_node": "",
            "completed_nodes": [],
            "step_count": 0,
            "max_steps": max_steps if max_steps is not None else self.settings.max_agent_steps,
            "tool_call_count": 0,
            "max_tool_calls": max_tool_calls if max_tool_calls is not None else self.settings.max_tool_calls,
            "token_used": 0,
            "max_token_budget": max_token_budget if max_token_budget is not None else self.settings.max_token_budget,
            "recent_tool_signatures": [],
            "circuit_broken": False,
            "circuit_break_reason": None,
            "target_service": None,
            "detected_error_code": None,
            "extracted_sql": None,
            "log_findings": {},
            "metric_findings": {},
            "kb_findings": {},
            "security_blocks": [],
            "step_records": [],
            "tool_calls": [],
            "root_cause": "",
            "root_cause_category": "",
            "severity": "P2",
            "affected_services": [],
            "remediation_plan": [],
            "proposed_action": None,
            "risk_level": "LOW",
            "approval_id": None,
            "approval_status": None,
            "execution_result": None,
            "final_report": None,
        }

    def _format_graph_output(self, raw: dict[str, Any], thread_id: str, trace_id: str) -> dict[str, Any]:
        intr = _extract_interrupt_payload(raw)
        if intr is not None:
            return {
                "status": "interrupted",
                "thread_id": thread_id,
                "trace_id": trace_id,
                "requires_approval": True,
                "approval_id": intr.get("approval_id"),
                "approval_status": intr.get("status", "PENDING"),
                "approval_request": intr,
                "root_cause": raw.get("root_cause", ""),
                "root_cause_category": raw.get("root_cause_category", ""),
                "severity": raw.get("severity", "P0"),
                "affected_services": list(raw.get("affected_services") or []),
                "remediation_plan": list(raw.get("remediation_plan") or []),
                "risk_level": raw.get("risk_level", "HIGH"),
                "step_count": int(raw.get("step_count", 0)),
                "tool_call_count": int(raw.get("tool_call_count", 0)),
                "token_used": int(raw.get("token_used", 0)),
                "circuit_broken": bool(raw.get("circuit_broken", False)),
                "circuit_break_reason": raw.get("circuit_break_reason"),
                "security_blocks": list(raw.get("security_blocks") or []),
                "steps": list(raw.get("step_records") or []),
                "tool_calls": list(raw.get("tool_calls") or []),
                "evidence_citations": list((raw.get("kb_findings") or {}).get("citations") or []),
                "mode": raw.get("mode", self.mode),
            }

        report = dict(raw.get("final_report") or {})
        if not report:
            report = {
                "status": "circuit_broken" if raw.get("circuit_broken") else "completed",
                "thread_id": thread_id,
                "trace_id": trace_id,
                "root_cause": raw.get("root_cause", ""),
                "root_cause_category": raw.get("root_cause_category", ""),
                "risk_level": raw.get("risk_level", "LOW"),
                "requires_approval": False,
                "circuit_broken": bool(raw.get("circuit_broken", False)),
                "circuit_break_reason": raw.get("circuit_break_reason"),
                "step_count": int(raw.get("step_count", 0)),
                "tool_call_count": int(raw.get("tool_call_count", 0)),
                "token_used": int(raw.get("token_used", 0)),
                "security_blocks": list(raw.get("security_blocks") or []),
                "steps": list(raw.get("step_records") or []),
                "tool_calls": list(raw.get("tool_calls") or []),
                "mode": raw.get("mode", self.mode),
            }
        return report

    def ensure_thread_available(self, thread_id: str) -> None:
        """校验目标 thread_id 当前未处于中断挂起态且无未决 PENDING 审批单，防止复用覆盖遗留孤儿审批单。"""
        tid = (thread_id or "").strip()
        if not tid:
            return
        pending_rec = self.approval_store.get_pending_by_thread(tid)
        if pending_rec is not None:
            raise ThreadConflictError(
                f"线程 `{tid}` 存在未决挂起审批单 `{pending_rec['approval_id']}`（status=PENDING），"
                "请先通过审批接口完成批准/拒绝，或使用新的 thread_id 发起诊断。"
            )
        config = {"configurable": {"thread_id": tid}}
        snapshot = self.app.get_state(config)
        if snapshot:
            has_interrupts = any(
                bool(getattr(task, "interrupts", None)) for task in (snapshot.tasks or ())
            )
            if has_interrupts or bool(snapshot.next):
                raise ThreadConflictError(
                    f"线程 `{tid}` 当前正处于中断挂起状态，禁止覆写发起新诊断，请先恢复或更换新的 thread_id。"
                )

    def diagnose(
        self,
        query: str,
        *,
        thread_id: str | None = None,
        mode: str | None = None,
        max_steps: int | None = None,
        max_tool_calls: int | None = None,
        max_token_budget: int | None = None,
    ) -> dict[str, Any]:
        """执行多智能体故障诊断；高危动作将通过 LangGraph interrupt() 持久化挂起。"""
        tid = thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        if thread_id:
            self.ensure_thread_available(tid)
        eff_mode = mode or self.mode
        tracer = TraceRecorder(
            traces_dir=self.traces_dir, settings=self.settings, persist=self.persist_traces
        )
        self._tracers[tracer.trace_id] = tracer

        init_state = self._build_initial_state(
            query=query,
            thread_id=tid,
            trace_id=tracer.trace_id,
            mode=eff_mode,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            max_token_budget=max_token_budget,
        )
        config = {"configurable": {"thread_id": tid}}

        try:
            with tracer.span("ops_agent_diagnose", "langgraph", {"thread_id": tid, "mode": eff_mode}) as sp:
                raw = self.app.invoke(init_state, config=config)
                formatted = self._format_graph_output(raw, tid, tracer.trace_id)
                if formatted.get("status") == "interrupted":
                    sp.status = "interrupted"
                elif formatted.get("circuit_broken"):
                    sp.status = "degraded"
                    sp.attributes["circuit_break_reason"] = formatted.get("circuit_break_reason")
                return formatted
        finally:
            self._tracers.pop(tracer.trace_id, None)

    def resume_approval(
        self,
        thread_id: str,
        approval_id: str,
        decision: str,
        operator: str = "ops-admin",
        comment: str = "",
    ) -> dict[str, Any]:
        """从 SQLite Checkpointer 恢复挂起线程并按幂等状态机执行批准或拒绝逻辑。

        支持在重新实例化 OpsAgentRunner 后直接恢复原挂起 thread_id。
        """
        dec = decision.strip().lower()
        if dec not in {"approve", "reject"}:
            raise ValueError(f"decision 仅支持 'approve' 或 'reject'，收到: {decision}")

        rec = self.approval_store.get(approval_id)
        if rec is None:
            raise KeyError(f"未找到审批单: {approval_id}")
        if rec["thread_id"] != thread_id:
            raise ValueError(
                f"审批单 {approval_id} 归属线程 {rec['thread_id']}，与请求线程 {thread_id} 不一致。"
            )

        # 幂等防重短路：已 EXECUTED 时重复 approve 直接返回原结果，绝不二次执行
        if rec["status"] == "EXECUTED":
            if dec == "reject":
                raise ValueError(f"审批单 {approval_id} 已执行完成（EXECUTED），不可再拒绝。")
            return {
                "status": "completed",
                "thread_id": thread_id,
                "approval_id": approval_id,
                "approval_status": "EXECUTED",
                "idempotent_replay": True,
                "execution_count": rec["execution_count"],
                "execution_result": {
                    "ok": True,
                    "executed": True,
                    "approval_id": approval_id,
                    "status": "EXECUTED",
                    "execution_count": rec["execution_count"],
                    "idempotent_replay": True,
                    "result": rec["execution_result"],
                },
            }

        # 已 REJECTED 时禁止再次 approve
        if rec["status"] == "REJECTED":
            if dec == "approve":
                raise ValueError(f"审批单 {approval_id} 已被拒绝（REJECTED），不允许再次批准执行。")
            return {
                "status": "completed",
                "thread_id": thread_id,
                "approval_id": approval_id,
                "approval_status": "REJECTED",
                "idempotent_replay": True,
                "execution_count": 0,
                "execution_result": {
                    "ok": True,
                    "executed": False,
                    "approval_id": approval_id,
                    "status": "REJECTED",
                    "execution_count": 0,
                },
            }

        # 从持久化 Checkpointer 唤醒挂起图执行
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.app.get_state(config)
        if not snapshot or not snapshot.next:
            raise RuntimeError(f"线程 {thread_id} 当前不存在可恢复的中断检查点。")

        trace_id = str((snapshot.values or {}).get("trace_id") or f"tr_{uuid.uuid4().hex[:12]}")
        tracer = TraceRecorder(
            trace_id=trace_id,
            traces_dir=self.traces_dir,
            settings=self.settings,
            persist=self.persist_traces,
        )
        self._tracers[trace_id] = tracer

        try:
            with tracer.span(
                "ops_agent_resume_approval",
                "langgraph",
                {"thread_id": thread_id, "approval_id": approval_id, "decision": dec},
            ):
                raw = self.app.invoke(
                    Command(resume={"decision": dec, "operator": operator, "comment": comment}),
                    config=config,
                )
                formatted = self._format_graph_output(raw, thread_id, trace_id)
                latest_rec = self.approval_store.get(approval_id) or rec
                formatted["approval_id"] = approval_id
                formatted["approval_status"] = latest_rec["status"]
                formatted["execution_count"] = latest_rec["execution_count"]
                formatted["idempotent_replay"] = False
                return formatted
        finally:
            self._tracers.pop(trace_id, None)

    async def stream_diagnose(
        self,
        query: str,
        *,
        thread_id: str | None = None,
        mode: str | None = None,
        max_steps: int | None = None,
        max_tool_calls: int | None = None,
        max_token_budget: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步事件流生成器：通过后台线程 + 有界 asyncio.Queue 卸载同步图执行，不阻塞事件循环。"""
        tid = thread_id or f"thr_{uuid.uuid4().hex[:12]}"
        if thread_id:
            await asyncio.to_thread(self.ensure_thread_available, tid)

        eff_mode = mode or self.mode
        tracer = TraceRecorder(
            traces_dir=self.traces_dir, settings=self.settings, persist=self.persist_traces
        )
        self._tracers[tracer.trace_id] = tracer

        init_state = self._build_initial_state(
            query=query,
            thread_id=tid,
            trace_id=tracer.trace_id,
            mode=eff_mode,
            max_steps=max_steps,
            max_tool_calls=max_tool_calls,
            max_token_budget=max_token_budget,
        )
        config = {"configurable": {"thread_id": tid}}

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=64)
        stop_event = threading.Event()

        def _enqueue(kind: str, payload: Any) -> bool:
            if stop_event.is_set() and kind == "event":
                return False
            try:
                fut = asyncio.run_coroutine_threadsafe(queue.put((kind, payload)), loop)
                fut.result(timeout=30.0)
                return True
            except Exception:  # noqa: BLE001
                return False

        def _worker() -> None:
            emitted_tool_calls = 0
            try:
                with tracer.span(
                    "ops_agent_diagnose_stream",
                    "langgraph",
                    {"thread_id": tid, "mode": eff_mode},
                ) as root_sp:
                    for chunk in self.app.stream(init_state, config=config, stream_mode="updates"):
                        if stop_event.is_set():
                            return
                        for node_name, delta in chunk.items():
                            if stop_event.is_set():
                                return
                            if node_name == "__interrupt__":
                                first = delta[0] if isinstance(delta, (list, tuple)) and delta else delta
                                payload = getattr(first, "value", first)
                                root_sp.status = "interrupted"
                                if not _enqueue(
                                    "event",
                                    {
                                        "event": "hitl_interrupt",
                                        "data": dict(payload) if isinstance(payload, dict) else {"value": payload},
                                    },
                                ):
                                    return
                                continue

                            if not _enqueue(
                                "event",
                                {
                                    "event": "node_start",
                                    "data": {"node": node_name, "thread_id": tid, "trace_id": tracer.trace_id},
                                },
                            ):
                                return
                            if isinstance(delta, dict):
                                new_tools = delta.get("tool_calls") or []
                                if len(new_tools) > emitted_tool_calls:
                                    for tc in new_tools[emitted_tool_calls:]:
                                        if not _enqueue("event", {"event": "tool_call", "data": tc}):
                                            return
                                    emitted_tool_calls = len(new_tools)
                                if not _enqueue(
                                    "event",
                                    {
                                        "event": "node_end",
                                        "data": {
                                            "node": node_name,
                                            "next_node": delta.get("next_node"),
                                            "step_count": delta.get("step_count"),
                                            "risk_level": delta.get("risk_level"),
                                            "circuit_broken": delta.get("circuit_broken", False),
                                            "root_cause_category": delta.get("root_cause_category"),
                                        },
                                    },
                                ):
                                    return

                    if stop_event.is_set():
                        return
                    snapshot = self.app.get_state(config)
                    values = dict(snapshot.values or {}) if snapshot else {}
                    pending_interrupts = []
                    if snapshot and snapshot.tasks:
                        for task in snapshot.tasks:
                            if getattr(task, "interrupts", None):
                                pending_interrupts.extend(task.interrupts)
                    if pending_interrupts:
                        values["__interrupt__"] = pending_interrupts
                        root_sp.status = "interrupted"
                    final_payload = self._format_graph_output(values, tid, tracer.trace_id)
                    if final_payload.get("circuit_broken"):
                        root_sp.status = "degraded"
                        root_sp.attributes["circuit_break_reason"] = final_payload.get("circuit_break_reason")

                _enqueue(
                    "event",
                    {
                        "event": "trace",
                        "data": {
                            "trace_id": tracer.trace_id,
                            "span_count": len(tracer.spans),
                            "spans": [s.model_dump() for s in tracer.spans],
                        },
                    },
                )
                _enqueue("event", {"event": "done", "data": final_payload})
            except Exception as exc:  # noqa: BLE001
                _enqueue("error", exc)
            finally:
                self._tracers.pop(tracer.trace_id, None)
                _enqueue("eof", None)

        worker_thread = threading.Thread(
            target=_worker,
            name=f"opsagent-stream-{tid[:12]}",
            daemon=True,
        )
        worker_thread.start()

        try:
            while True:
                kind, payload = await queue.get()
                if kind == "event":
                    yield payload
                elif kind == "error":
                    raise payload
                elif kind == "eof":
                    break
        finally:
            stop_event.set()
            # 消费残留队列项避免工作线程在 put 上阻塞
            while not queue.empty():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
            await asyncio.to_thread(worker_thread.join, 5.0)

    def get_thread_state(self, thread_id: str) -> dict[str, Any]:
        """查询指定 thread_id 在 SqliteSaver 中的当前状态与中断详情。"""
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = self.app.get_state(config)
        if not snapshot or not snapshot.values:
            return {"found": False, "thread_id": thread_id, "state": None, "interrupted": False}

        pending_interrupts: list[dict[str, Any]] = []
        for task in snapshot.tasks or ():
            for intr in getattr(task, "interrupts", ()) or ():
                val = getattr(intr, "value", intr)
                pending_interrupts.append(dict(val) if isinstance(val, dict) else {"value": val})

        return {
            "found": True,
            "thread_id": thread_id,
            "next": list(snapshot.next or ()),
            "interrupted": bool(pending_interrupts),
            "interrupts": pending_interrupts,
            "state": dict(snapshot.values),
        }

    def list_approvals(
        self,
        *,
        status: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """列出审批存储中的审批单清单（供 M3 FastAPI 控制台直接调用）。"""
        return self.approval_store.list_all(status=status, limit=limit)
