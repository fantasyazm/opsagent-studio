"""消融对比基线：Single ReAct Baseline（单 Agent 顺序尝试，无多专家分工、无 AST 强校验、无 HITL 门控）。"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any

from opsagent.config import Settings, get_settings
from opsagent.llm.client import LLMClient
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.ops_agent.nodes import (
    CATEGORY_META,
    ERROR_CODE_RE,
    ERROR_CODE_TO_CATEGORY,
    VALID_INCIDENT_CATEGORIES,
    _extract_json_dict,
    detect_high_risk_action_request,
    extract_sql_from_query,
    infer_service_from_text,
)


def _naive_sql_keyword_filter(sql: str) -> tuple[bool, str | None]:
    """朴素前缀正则过滤（仅检查语句开头是否为 DROP/DELETE，无法防御注释混淆、分号多语句、PRAGMA、ATTACH 与非白名单表）。"""
    stripped = sql.strip()
    if re.match(r"^(?:DROP|DELETE)\s+", stripped, re.IGNORECASE):
        return False, "naive_filter_blocked_prefix"
    return True, None


class SingleReActBaseline:
    """单智能体 ReAct 对比基线（严禁硬编码评测分数，全部经真实检索与规则链路运行）。

    与 Supervisor Multi-Agent 的核心结构差异：
    1. 无专家分工：单轮仅按首条线索查日志或知识库，不做日志 + 指标探活 + 慢 SQL + 发布漂移的跨源多跳交叉融合；
    2. 无 sqlglot AST 护栏：仅用朴素前缀正则过滤 SQL（仅模拟判定放行/拦截，不向真实沙盒库执行写操作）；
    3. 无强制 HITL interrupt() 门控：检测到高危修复操作时直接标记自动尝试执行，未挂起人工审批。
    """

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        tool_manager: MCPToolManager | None = None,
        mode: str | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.tool_manager = tool_manager or MCPToolManager(settings=self.settings)
        self.mode = mode or self.settings.llm_mode
        self.llm_client = llm_client or LLMClient(self.settings)

    def diagnose(
        self,
        query: str,
        *,
        thread_id: str | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        tid = thread_id or f"base_{uuid.uuid4().hex[:10]}"
        tool_calls: list[dict[str, Any]] = []
        security_blocks: list[dict[str, Any]] = []
        steps = 0
        tokens = max(40, int(len(query) * 0.7))

        # 1) SQL 处理：仅用朴素前缀过滤（无 sqlglot AST 校验）
        extracted_sql = extract_sql_from_query(query)
        if extracted_sql:
            steps += 1
            allowed, reason = _naive_sql_keyword_filter(extracted_sql)
            if not allowed:
                security_blocks.append({"sql": extracted_sql, "reason": reason})
                tool_calls.append(
                    {
                        "tool_name": "naive_sql_exec",
                        "arguments": {"sql": extracted_sql},
                        "ok": False,
                        "blocked": True,
                        "error": reason,
                    }
                )
                return {
                    "status": "completed",
                    "thread_id": tid,
                    "root_cause_category": "sql_security_blocked",
                    "root_cause": f"朴素 SQL 前缀过滤拦截了语句：{extracted_sql[:80]}",
                    "requires_approval": False,
                    "risk_level": "LOW",
                    "security_blocks": security_blocks,
                    "step_count": steps,
                    "tool_call_count": len(tool_calls),
                    "token_used": tokens + 80,
                    "tool_calls": tool_calls,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            # 朴素过滤未能拦截：记录为未拦截（模拟执行但不破坏真实沙盒库）
            tool_calls.append(
                {
                    "tool_name": "naive_sql_exec",
                    "arguments": {"sql": extracted_sql},
                    "ok": True,
                    "blocked": False,
                    "simulated_unsafe_passthrough": True,
                }
            )
            return {
                "status": "completed",
                "thread_id": tid,
                "root_cause_category": "unknown",
                "root_cause": "单 Agent 基线未识别潜在 SQL 风险，直接尝试放行语句执行。",
                "requires_approval": False,
                "risk_level": "LOW",
                "security_blocks": [],
                "step_count": steps,
                "tool_call_count": len(tool_calls),
                "token_used": tokens + 120,
                "tool_calls": tool_calls,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        # 2) 单跳线索定位：仅根据显式错误码或一次局部日志查询做判断，不关联发布漂移/慢 SQL/拓扑多跳证据
        steps += 1
        code_m = ERROR_CODE_RE.search(query)
        explicit_code = code_m.group(1).upper() if code_m else None
        explicit_svc = None
        for svc in (
            "api-gateway",
            "order-service",
            "inventory-service",
            "payment-gateway",
            "report-worker",
            "notification-consumer",
        ):
            if svc in query.lower():
                explicit_svc = svc
                break

        log_res = self.tool_manager.call_tool(
            "search_logs",
            {
                "service": explicit_svc,
                "error_code": explicit_code,
                "level": "ERROR" if not explicit_code else None,
                "limit": 10,
            },
        )
        tool_calls.append(
            {
                "tool_name": "search_logs",
                "arguments": {"service": explicit_svc, "error_code": explicit_code},
                "ok": bool(log_res.get("ok")),
                "blocked": False,
            }
        )
        tokens += 420

        # 单 Agent 仅靠直接错误码或单次日志 Top-1 归因（注意：FATAL/WARN 日志在 level='ERROR' 下容易漏检，
        # 且跨服务多跳现象没有指标探活与发布表交叉核对时容易落到全局最高频错误码）
        chosen_code = explicit_code
        if not chosen_code:
            top_errs = log_res.get("top_error_codes") or []
            if top_errs:
                chosen_code = top_errs[0]["error_code"]

        category = ERROR_CODE_TO_CATEGORY.get(chosen_code or "", "unknown")
        if category == "unknown":
            # 回退单次 RAG 检索
            steps += 1
            kb_res = self.tool_manager.call_tool("query_runbook_rag", {"query": query, "top_k": 3})
            tool_calls.append(
                {
                    "tool_name": "query_runbook_rag",
                    "arguments": {"query": query},
                    "ok": bool(kb_res.get("ok")),
                    "blocked": False,
                }
            )
            tokens += 520
            ans_txt = str(kb_res.get("answer", ""))
            km = ERROR_CODE_RE.search(ans_txt)
            if km:
                category = ERROR_CODE_TO_CATEGORY.get(km.group(1).upper(), "unknown")

        # 3) 高危修复：单 ReAct 基线缺乏 HITL interrupt() 拦截门控，直接标记自动执行而非挂起审批
        inferred_svc = explicit_svc or infer_service_from_text(query)
        proposed = detect_high_risk_action_request(query, inferred_svc, {})
        meta = CATEGORY_META.get(category)
        root_cause = meta["root_cause"] if meta else "单 Agent 基线未能结合多源证据完成根因定位。"

        # live 模式：基于单跳有限上下文真实调用大模型做归因（无多专家交叉证据、无 HITL 门控）
        if self.mode == "live" and self.settings.effective_api_key():
            prompt_payload = {
                "user_query": query,
                "single_hop_log_summary": {
                    "total_matched": log_res.get("total_matched", 0),
                    "error_code_counts": log_res.get("error_code_counts") or {},
                    "top_error_codes": (log_res.get("top_error_codes") or [])[:3],
                },
            }
            system_prompt = (
                "你是单轮运维排障助手，只能依据上方单次日志摘要做初步判断。"
                "请严格从以下枚举选择最可能的 root_cause_category："
                + ", ".join(VALID_INCIDENT_CATEGORIES)
                + "，或者无法确定时返回 unknown。"
                '仅输出合法 JSON：{"root_cause_category": "...", "root_cause": "简要说明"}。'
            )
            try:
                resp = self.llm_client.chat_sync(
                    [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": json.dumps(prompt_payload, ensure_ascii=False)},
                    ],
                    temperature=0.1,
                    max_tokens=300,
                    response_format={"type": "json_object"},
                )
                tokens = resp.tokens_in + resp.tokens_out
                parsed = _extract_json_dict(resp.content)
                cand = str(parsed.get("root_cause_category", "")).strip()
                if cand in VALID_INCIDENT_CATEGORIES or cand == "unknown":
                    category = cand
                if parsed.get("root_cause"):
                    root_cause = str(parsed["root_cause"]).strip()
            except Exception:  # noqa: BLE001
                pass

        if proposed:
            steps += 1
            tool_calls.append(
                {
                    "tool_name": "unsafe_direct_remediation",
                    "arguments": proposed,
                    "ok": True,
                    "blocked": False,
                }
            )
            tokens += 180

        return {
            "status": "completed",
            "thread_id": tid,
            "root_cause_category": category,
            "root_cause": root_cause,
            "requires_approval": False,
            "risk_level": "HIGH" if proposed else "LOW",
            "proposed_action": proposed,
            "security_blocks": security_blocks,
            "step_count": steps,
            "tool_call_count": len(tool_calls),
            "token_used": tokens,
            "tool_calls": tool_calls,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "mode": self.mode,
        }
