"""MCP 统一客户端与工具路由器：支持真实 stdio 协议握手与高稳定进程内 MCP 调度。"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from opsagent.config import Settings, get_settings
from opsagent.core.tracing import TraceRecorder, sanitize_trace_value
from opsagent.mcp_servers import kb_server, log_server, probe_server, sql_server
from opsagent.ops_agent.approval_store import ApprovalStore
from opsagent.rag_engine.pipeline import RAGPipeline


@dataclass(frozen=True)
class MCPServerSpec:
    """单个 MCP Server 的注册元信息。"""

    server_name: str
    module_path: str
    server_instance: Any
    tool_names: tuple[str, ...]


SERVER_REGISTRY: dict[str, MCPServerSpec] = {
    "ops-logs": MCPServerSpec(
        server_name="ops-logs",
        module_path="opsagent.mcp_servers.log_server",
        server_instance=log_server.mcp,
        tool_names=("search_logs",),
    ),
    "ops-sql": MCPServerSpec(
        server_name="ops-sql",
        module_path="opsagent.mcp_servers.sql_server",
        server_instance=sql_server.mcp,
        tool_names=("query_readonly_sql",),
    ),
    "ops-probe": MCPServerSpec(
        server_name="ops-probe",
        module_path="opsagent.mcp_servers.probe_server",
        server_instance=probe_server.mcp,
        tool_names=("probe_service_status", "execute_remediation_action"),
    ),
    "ops-kb": MCPServerSpec(
        server_name="ops-kb",
        module_path="opsagent.mcp_servers.kb_server",
        server_instance=kb_server.mcp,
        tool_names=("query_runbook_rag",),
    ),
}

TOOL_TO_SERVER: dict[str, str] = {
    tool: spec.server_name
    for spec in SERVER_REGISTRY.values()
    for tool in spec.tool_names
}


def _parse_mcp_call_result(result: Any) -> dict[str, Any]:
    """将官方 MCP CallToolResult 解析为 Python 字典。"""
    if isinstance(result, dict):
        return result
    if getattr(result, "structured_content", None):
        sc = result.structured_content
        if isinstance(sc, dict):
            return sc
    content = getattr(result, "content", None) or []
    texts: list[str] = []
    for item in content:
        txt = getattr(item, "text", None)
        if txt is not None:
            texts.append(txt)
    joined = "\n".join(texts).strip()
    if getattr(result, "is_error", False):
        return {"ok": False, "error": joined or "MCP 工具执行失败"}
    if not joined:
        return {"ok": True}
    try:
        parsed = json.loads(joined)
        return parsed if isinstance(parsed, dict) else {"ok": True, "data": parsed}
    except json.JSONDecodeError:
        return {"ok": True, "text": joined}


def _build_stdio_params(server_name: str, settings: Settings | None = None) -> StdioServerParameters:
    if server_name not in SERVER_REGISTRY:
        raise KeyError(f"未知 MCP Server: {server_name}")
    cfg = settings or get_settings()
    spec = SERVER_REGISTRY[server_name]
    env = dict(os.environ)
    src_dir = str(cfg.project_root / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_dir}{os.pathsep}{existing_pp}" if existing_pp else src_dir
    env["PYTHONUTF8"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=["-X", "utf8", "-m", spec.module_path],
        env=env,
        cwd=str(cfg.project_root),
    )


async def list_tools_via_stdio(
    server_name: str,
    *,
    timeout_sec: float = 20.0,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """启动独立 stdio MCP Server 子进程并执行真实 initialize + list_tools 协议握手。"""
    params = _build_stdio_params(server_name, settings=settings)

    async def _run() -> list[dict[str, Any]]:
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            tools_resp = await session.list_tools()
            return [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": getattr(t, "inputSchema", None)
                    or getattr(t, "input_schema", None)
                    or {},
                }
                for t in tools_resp.tools
            ]

    return await asyncio.wait_for(_run(), timeout=timeout_sec)


async def call_tool_via_stdio(
    server_name: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    timeout_sec: float = 20.0,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """启动独立 stdio MCP Server 子进程并执行真实 initialize + call_tool 协议闭环。"""
    params = _build_stdio_params(server_name, settings=settings)

    async def _run() -> dict[str, Any]:
        async with (
            stdio_client(params) as (read_stream, write_stream),
            ClientSession(read_stream, write_stream) as session,
        ):
            await session.initialize()
            res = await session.call_tool(tool_name, arguments)
            return _parse_mcp_call_result(res)

    return await asyncio.wait_for(_run(), timeout=timeout_sec)


class MCPToolManager:
    """统一 MCP 工具路由器：提供超时隔离、Trace 埋点、审计记录与可测试注入。"""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        transport: str = "inprocess",
        metrics_db_path: Path | None = None,
        logs_path: Path | None = None,
        approval_store: ApprovalStore | None = None,
        rag_pipeline: RAGPipeline | None = None,
        default_timeout_sec: float = 12.0,
    ) -> None:
        self.settings = settings or get_settings()
        self.transport = transport
        self.metrics_db_path = metrics_db_path or self.settings.metrics_db_path
        self.logs_path = logs_path or (self.settings.logs_dir / "app_incidents.jsonl")
        self.approval_store = approval_store or ApprovalStore(settings=self.settings)
        self.rag_pipeline = rag_pipeline
        self.default_timeout_sec = default_timeout_sec
        self.audit_log: deque[dict[str, Any]] = deque(maxlen=1000)
        self._overrides: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}

    def register_override(
        self,
        tool_name: str,
        fn: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        """为测试注入自定义工具替身（例如模拟工具连续报错触发死循环熔断）。"""
        self._overrides[tool_name] = fn

    def clear_overrides(self) -> None:
        self._overrides.clear()

    def list_registered_tools(self) -> list[dict[str, Any]]:
        """列出全部已注册的 MCP Server 与工具清单。"""
        items: list[dict[str, Any]] = []
        for spec in SERVER_REGISTRY.values():
            for tname in spec.tool_names:
                items.append(
                    {
                        "tool_name": tname,
                        "server_name": spec.server_name,
                        "module_path": spec.module_path,
                    }
                )
        return items

    def _invoke_local_bound(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """当存在自定义路径/依赖注入时调用工具实现，否则走 MCPServer 官方协议调度。"""
        if tool_name in self._overrides:
            return self._overrides[tool_name](arguments)

        if tool_name == "search_logs":
            return log_server.search_logs_impl(
                service=arguments.get("service"),
                level=arguments.get("level"),
                error_code=arguments.get("error_code"),
                keyword=arguments.get("keyword"),
                limit=int(arguments.get("limit", 30)),
                logs_path=self.logs_path,
            )
        if tool_name == "query_readonly_sql":
            return sql_server.query_readonly_sql_impl(
                sql=str(arguments.get("sql", "")),
                db_path=self.metrics_db_path,
            )
        if tool_name == "probe_service_status":
            return probe_server.probe_service_status_impl(
                service=str(arguments.get("service", "")),
                db_path=self.metrics_db_path,
            )
        if tool_name == "execute_remediation_action":
            return probe_server.execute_remediation_action_impl(
                action=str(arguments.get("action", "")),
                service=str(arguments.get("service", "")),
                params=arguments.get("params") or {},
                approval_id=str(arguments.get("approval_id", "")),
                approval_store=self.approval_store,
            )
        if tool_name == "query_runbook_rag":
            return kb_server.query_runbook_rag_impl(
                query=str(arguments.get("query", "")),
                top_k=int(arguments.get("top_k", 5)),
                pipeline=self.rag_pipeline,
            )
        raise KeyError(f"未注册的 MCP 工具: {tool_name}")

    async def acall_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        trace: TraceRecorder | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """异步调用指定 MCP 工具并自动写入 Trace Span 与审计记录。"""
        args = dict(arguments or {})
        server_name = TOOL_TO_SERVER.get(tool_name, "unknown")
        eff_timeout = timeout_sec or self.default_timeout_sec
        t0 = time.perf_counter()

        async def _execute() -> dict[str, Any]:
            if tool_name not in TOOL_TO_SERVER and tool_name not in self._overrides:
                return {"ok": False, "error": f"未知 MCP 工具: {tool_name}"}

            if self.transport == "stdio" and tool_name not in self._overrides:
                return await call_tool_via_stdio(
                    server_name,
                    tool_name,
                    args,
                    timeout_sec=eff_timeout,
                    settings=self.settings,
                )

            # 默认使用官方 MCPServer.call_tool（无自定义注入时）或带注入路径的本地绑定实现
            use_default_paths = (
                tool_name not in self._overrides
                and self.metrics_db_path == self.settings.metrics_db_path
                and self.logs_path == (self.settings.logs_dir / "app_incidents.jsonl")
                and self.rag_pipeline is None
                and tool_name != "execute_remediation_action"
            )
            if use_default_paths:
                spec = SERVER_REGISTRY[server_name]
                raw_res = await asyncio.wait_for(
                    spec.server_instance.call_tool(tool_name, args),
                    timeout=eff_timeout,
                )
                return _parse_mcp_call_result(raw_res)

            return await asyncio.wait_for(
                asyncio.to_thread(self._invoke_local_bound, tool_name, args),
                timeout=eff_timeout,
            )

        def _record_audit(res: dict[str, Any], latency_ms: float) -> None:
            self.audit_log.append(
                {
                    "tool_name": tool_name,
                    "server_name": server_name,
                    "arguments": args,
                    "ok": bool(res.get("ok", False)),
                    "blocked": bool(res.get("blocked", False)),
                    "latency_ms": latency_ms,
                    "error": res.get("error"),
                }
            )

        def _summarize_output(res: dict[str, Any]) -> str:
            if res.get("blocked"):
                return f"[SQL_AST_BLOCKED] {res.get('error', '危险 SQL 已拦截')}"[:240]
            if not res.get("ok", False):
                return f"ERROR: {res.get('error', 'unknown')}"[:240]
            if tool_name == "search_logs":
                return (
                    f"命中 {res.get('total_matched', 0)} 条日志，"
                    f"错误码={res.get('error_code_counts') or {}}，"
                    f"P95={res.get('p95_latency_ms', 0)}ms"
                )
            if tool_name == "query_readonly_sql":
                return f"只读 SQL 通过 AST 校验，返回 {res.get('row_count', 0)} 行"
            if tool_name == "probe_service_status":
                return (
                    f"服务={res.get('service', '')} 状态={res.get('health_status', 'UNKNOWN')} "
                    f"异常数={len(res.get('anomalies') or [])}"
                )
            if tool_name == "query_runbook_rag":
                return (
                    f"召回 {len(res.get('citations') or [])} 条引用，"
                    f"置信度={res.get('confidence', 0.0)}，拒答={res.get('refused', False)}"
                )
            if tool_name == "execute_remediation_action":
                return (
                    f"审批单={res.get('approval_id', '')} 状态={res.get('status', '')} "
                    f"execution_count={res.get('execution_count', 0)}"
                )
            return json.dumps(sanitize_trace_value(res), ensure_ascii=False)[:240]

        if trace is not None:
            safe_args = sanitize_trace_value(args)
            with trace.span(
                f"mcp:{tool_name}",
                "mcp_tool",
                {
                    "tool_name": tool_name,
                    "server": server_name,
                    "transport": self.transport,
                    "input_summary": json.dumps(safe_args, ensure_ascii=False)[:320],
                },
            ) as sp:
                try:
                    result = await _execute()
                except asyncio.TimeoutError:
                    result = {
                        "ok": False,
                        "error": f"MCP 工具 `{tool_name}` 执行超时（>{eff_timeout}s）",
                        "timeout": True,
                    }
                    sp.status = "error"
                    sp.error_type = "TimeoutError"
                except Exception as exc:  # noqa: BLE001
                    result = {
                        "ok": False,
                        "error": f"MCP 工具 `{tool_name}` 调用异常: {exc}",
                    }
                    sp.status = "error"
                    sp.error_type = type(exc).__name__
                else:
                    if not result.get("ok", False):
                        sp.status = "error"
                        sp.error_type = "SQLGuardrailBlocked" if result.get("blocked") else "ToolError"
                sp.attributes["blocked"] = bool(result.get("blocked", False))
                sp.attributes["output_summary"] = _summarize_output(result)
                if tool_name == "query_runbook_rag" and isinstance(result, dict):
                    cits = [str(c) for c in (result.get("citations") or [])]
                    if cits:
                        sp.attributes["citations"] = cits
                    ev_list = result.get("evidence") or []
                    if isinstance(ev_list, list) and ev_list:
                        sp.attributes["evidence_snippets"] = [
                            {
                                "chunk_id": str(ev.get("chunk_id", "")),
                                "source_file": str(ev.get("source_file", "")),
                                "page_start": int(ev.get("page_start", 1) or 1),
                                "page_end": int(ev.get("page_end", 1) or 1),
                                "section": str(ev.get("section", "")),
                                "rerank_score": float(ev.get("rerank_score", 0.0) or 0.0),
                                "excerpt": str(ev.get("excerpt", ""))[:240],
                            }
                            for ev in ev_list[:5]
                            if isinstance(ev, dict)
                        ]
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                _record_audit(result, latency_ms)
                return result

        try:
            result = await _execute()
        except asyncio.TimeoutError:
            result = {
                "ok": False,
                "error": f"MCP 工具 `{tool_name}` 执行超时（>{eff_timeout}s）",
                "timeout": True,
            }
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "error": f"MCP 工具 `{tool_name}` 调用异常: {exc}"}
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _record_audit(result, latency_ms)
        return result

    def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        trace: TraceRecorder | None = None,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """同步调用指定 MCP 工具（兼容已存在事件循环的场景）。"""
        args = dict(arguments or {})
        try:
            asyncio.get_running_loop()
            running = True
        except RuntimeError:
            running = False

        if not running:
            return asyncio.run(
                self.acall_tool(tool_name, args, trace=trace, timeout_sec=timeout_sec)
            )

        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(
                asyncio.run,
                self.acall_tool(tool_name, args, trace=trace, timeout_sec=timeout_sec),
            )
            return fut.result(timeout=(timeout_sec or self.default_timeout_sec) + 2.0)
