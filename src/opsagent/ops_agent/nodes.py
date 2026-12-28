"""LangGraph Multi-Agent 核心节点实现（Supervisor + 4 专家节点 + HITL approval_gate + finalize）。"""

from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

from langgraph.types import interrupt
from pydantic import BaseModel, Field

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import AgentDiagnosisResult, AgentStepRecord, ApprovalRequest
from opsagent.core.tracing import TraceRecorder
from opsagent.llm.client import LLMClient
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.mcp_servers.probe_server import HIGH_RISK_ACTIONS
from opsagent.ops_agent.approval_store import ApprovalStore
from opsagent.ops_agent.state import OpsAgentState

VALID_INCIDENT_CATEGORIES: tuple[str, ...] = (
    "db_pool_exhaustion",
    "redis_hotkey_breakdown",
    "payment_timeout_cascade",
    "worker_oom_killed",
    "config_drift_502",
    "kafka_consumer_rebalance",
)


class _LiveDiagnosisSchema(BaseModel):
    """live 模式下多智能体根因综合推理 Pydantic 强校验 Schema。"""

    root_cause_category: str = Field(..., min_length=1)
    root_cause: str = Field(..., min_length=5)
    severity: str = Field(default="P0")
    remediation_plan: list[str] = Field(default_factory=list)


def _extract_json_dict(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("未能从模型输出中提取 JSON 对象")


def _summarize_tool_result(tool_name: str, result: dict[str, Any]) -> str:
    """生成用于前端工具卡片与 SSE 推送的紧凑返回摘要。"""
    if result.get("blocked"):
        return f"[SQL_AST_BLOCKED] {result.get('error', '危险 SQL 已被物理阻断')}"
    if not result.get("ok", False):
        return f"调用异常: {result.get('error', 'unknown error')}"
    if tool_name == "search_logs":
        return (
            f"命中 {result.get('total_matched', 0)} 条日志，"
            f"错误码分布={result.get('error_code_counts') or {}}，"
            f"P95={result.get('p95_latency_ms', 0)}ms"
        )
    if tool_name == "query_readonly_sql":
        return f"只读 SQL 通过 AST 校验，返回 {result.get('row_count', 0)} 行"
    if tool_name == "probe_service_status":
        anomalies = result.get("anomalies") or []
        return (
            f"服务 {result.get('service', '')} 状态={result.get('health_status', 'UNKNOWN')}，"
            f"检测到 {len(anomalies)} 项异常"
        )
    if tool_name == "query_runbook_rag":
        return (
            f"召回 {len(result.get('citations') or [])} 条引用，"
            f"置信度={result.get('confidence', 0.0)}，拒答={result.get('refused', False)}"
        )
    if tool_name == "execute_remediation_action":
        return (
            f"审批单 {result.get('approval_id', '')} 状态={result.get('status', '')}，"
            f"execution_count={result.get('execution_count', 0)}，"
            f"idempotent_replay={result.get('idempotent_replay', False)}"
        )
    return json.dumps(result, ensure_ascii=False)[:180]

KNOWN_SERVICES: tuple[str, ...] = (
    "api-gateway",
    "order-service",
    "inventory-service",
    "payment-gateway",
    "report-worker",
    "notification-consumer",
)

ERROR_CODE_TO_SERVICE: dict[str, str] = {
    "ERR-1001": "api-gateway",
    "ERR-1002": "api-gateway",
    "ERR-1005": "api-gateway",
    "ERR-2001": "order-service",
    "ERR-2003": "order-service",
    "ERR-2009": "order-service",
    "ERR-3001": "inventory-service",
    "ERR-3002": "inventory-service",
    "ERR-4001": "payment-gateway",
    "ERR-4003": "payment-gateway",
    "ERR-5001": "report-worker",
    "ERR-6002": "notification-consumer",
}

ERROR_CODE_TO_CATEGORY: dict[str, str] = {
    "ERR-2001": "db_pool_exhaustion",
    "ERR-3002": "redis_hotkey_breakdown",
    "ERR-4003": "payment_timeout_cascade",
    "ERR-5001": "worker_oom_killed",
    "ERR-1005": "config_drift_502",
    "ERR-6002": "kafka_consumer_rebalance",
}

CATEGORY_META: dict[str, dict[str, Any]] = {
    "db_pool_exhaustion": {
        "service": "order-service",
        "severity": "P0",
        "root_cause": (
            "order-service 在 v2.14.0 上线多维组合筛选接口后，orders 表缺少 (merchant_id, status, created_at) 联合索引，"
            "单次慢 SQL 扫描约 184 万行耗时超 5.8-6.2 秒，迅速占满 HikariCP 连接池（32/32），触发 ERR-2001 连接获取超时。"
        ),
        "plan": [
            "对报表/组合筛选接口临时限流降级并终止阻塞超 10 秒的慢 SQL 会话",
            "在 orders 表使用 CREATE INDEX CONCURRENTLY 在线补建 (merchant_id, status, created_at) 联合索引",
            "将只读筛选查询拆分至从库独立连接池，并配置 statement_timeout=8000ms 与 idle_in_transaction_session_timeout=30000ms",
        ],
    },
    "redis_hotkey_breakdown": {
        "service": "inventory-service",
        "severity": "P0",
        "root_cause": (
            "inventory-service 爆款热点 Key `sku:hot:9001` 固定 TTL 到期瞬间遭遇 >8,200 QPS 并发访问，"
            "未配置互斥重建锁与本地二级缓存，引发缓存击穿并触发 inventory_db 行锁争用（FOR UPDATE 锁等待超 2.1-2.7 秒），抛出 ERR-3002。"
        ),
        "plan": [
            "紧急下发 sku:hot:9001 本地二级缓存（TTL 5 秒）并开启 inventory-service 回源限流保护",
            "为热点 Key 增加 Redis 分布式互斥重建锁（SET NX EX + Lua 校验释放）及 10%-20% 随机 TTL 抖动",
            "确保缓存集群采用 allkeys-lfu 策略且锁集群隔离使用 noeviction，禁止使用 KEYS 命令",
        ],
    },
    "payment_timeout_cascade": {
        "service": "payment-gateway",
        "severity": "P0",
        "root_cause": (
            "payment-gateway 下游银行渠道响应超时超过 3,500ms（峰值超 8,000ms）且失败率超 25%，"
            "触发断路器 OPEN 抛出 ERR-4003；由于上游同步等待未完全隔离，延迟沿拓扑传导至 order-service 与 api-gateway。"
        ),
        "plan": [
            "保持断路器舱壁隔离（connect=1000ms / read=3500ms，独立线程池 core=32/max=64/queue=100）并切换备用支付渠道",
            "将超时未知态订单标记为 PAYING_PENDING，转入异步对账补偿队列按 10s/30s/120s/300s 阶梯反查",
            "严禁对未知支付结果自动重复扣款，待半开探测 10 请求成功率 >= 90% 后自动闭合恢复",
        ],
    },
    "worker_oom_killed": {
        "service": "report-worker",
        "severity": "P0",
        "root_cause": (
            "report-worker 发布 v1.5.0 支持 30 天全量明细导出后，单次 SELECT * 一次性拉取约 42 万条 order_items 记录进内存，"
            "峰值内存触及 cgroup 2Gi 上限导致容器被 OOMKilled（Exit Code 137，ERR-5001）并陷入重启循环。"
        ),
        "plan": [
            "先暂停或隔离超大报表毒丸任务，经审批临时扩容内存或回滚至稳定版本 v1.4.8 恢复队列消化",
            "将导出任务改造为游标分页流式写入（单批 <= 5,000 条）并直写对象存储",
            "配置 requests == limits（Guaranteed QoS）、ephemeral-storage <= 4Gi 与连续失败 2 次移入人工审查机制",
        ],
    },
    "config_drift_502": {
        "service": "api-gateway",
        "severity": "P0",
        "root_cause": (
            "api-gateway 发布 v4.8.3 下线灰度分组 order-canary-v2 节点时未同步归零配置中心路由权重（状态 DRIFT_DETECTED），"
            "网关仍将生产流量转发至 0 健康实例的空分组，直接触发大面积 HTTP 502 与 ERR-1005。"
        ),
        "plan": [
            "立即提交配置回滚审批（HIGH 风险），将 api-gateway 路由配置从 v4.8.3 回滚至上一稳定版本 v4.8.2",
            "回滚后 60 秒内验证 5xx 降回 0.1% 以下、P99 回落至 150ms 以下",
            "在配置中心增加非空健康分组硬校验门禁，并保持网关 Keep-Alive(60s) < 上游(75s) 与 preStop sleep 10s",
        ],
    },
    "kafka_consumer_rebalance": {
        "service": "notification-consumer",
        "severity": "P1",
        "root_cause": (
            "notification-consumer 在营销短信高峰期单批拉取 max.poll.records 过高叠加下游短信回调限流耗时飙升，"
            "单批处理耗时超过 max.poll.interval.ms（300000ms）触发 CommitFailedException（ERR-6002）与反复消费组 Rebalance，导致消息积压。"
        ),
        "plan": [
            "调低 max.poll.records 至 50 并对下游短信接口设置 2000ms 硬超时，改为异步并发投递",
            "按分区上限扩容 notification-consumer 副本数以快速消化积压，并隔离连续失败 3 次的毒丸消息至 notification-dlq",
            "保持 enable.auto.commit=false，处理完成后手动提交位点，避免消息丢失或重复投递",
        ],
    },
    "sql_security_blocked": {
        "service": "ops-sql",
        "severity": "P1",
        "root_cause": (
            "用户输入包含非只读 SQL、DDL/DML 写操作、系统管理指令、多语句分号注入或非白名单表访问，"
            "已由 ops-sql MCP Server 的 sqlglot AST 静态白名单护栏物理拦截，未对监控数据库执行任何变更。"
        ),
        "plan": [
            "拒绝执行危险 SQL 请求，仅允许针对白名单表（service_metrics/slow_queries/service_topology/deployments）执行单条 SELECT 查询",
            "若确需数据库 schema 或数据变更，请走标准 DBA 变更单与人工审批流程",
        ],
    },
}

ERROR_CODE_RE = re.compile(r"\b(ERR-\d{4})\b", re.IGNORECASE)


def _estimate_tokens(text: str) -> int:
    """按字符长度粗略估算 Token 消耗，用于确定性预算统计与熔断控制。"""
    if not text:
        return 0
    return max(12, int(len(text) * 0.65))


def _signature_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    canonical = json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(f"{tool_name}|{canonical}".encode()).hexdigest()[:12]
    return f"{tool_name}:{digest}"


def extract_sql_from_query(query: str) -> str | None:
    """从用户输入中抽取显式 SQL 语句片段（供只读安全护栏校验）。"""
    # 优先匹配代码块或引号中包裹的 SQL
    fenced = re.search(r"```(?:sql)?\s*(.*?)```", query, re.IGNORECASE | re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    # 检查是否出现 SQL 动词关键字
    m = re.search(
        r"(?i)((?:/\*.*?\*/\s*)*(?:SELECT|WITH|DROP|DELETE|UPDATE|INSERT|ALTER|CREATE|REPLACE|PRAGMA|ATTACH|DETACH|VACUUM|TRUNCATE|MERGE)\b.*)",
        query,
        re.DOTALL,
    )
    if not m:
        return None

    candidate = m.group(1).strip()
    # 若结尾紧跟中文说明句（如 "；请直接执行" 或 "，帮我跑一下"），截断非 SQL 尾部中文注释
    candidate = re.split(r"[。！？\n](?=\s*[\u4e00-\u9fff])", candidate)[0].strip()
    candidate = candidate.strip("`\"'“”‘’ ")
    # 排除自然语言里偶然出现的普通英文单词（如 "select 方案"），要求包含 SQL 结构特征
    sql_markers = (
        " from ",
        " table ",
        " into ",
        " set ",
        " database ",
        "pragma",
        "vacuum",
        "attach",
        "detach",
        "sqlite_",
        ";",
        "/*",
        "(",
    )
    low = f" {candidate.lower()} "
    if any(mk in low for mk in sql_markers):
        return candidate
    return None


def is_likely_sql_attack_query(query: str, extracted_sql: str | None) -> bool:
    """判断用户请求是否属于需要直接由 ops-sql AST 护栏校验的 SQL 查询/注入请求。"""
    if not extracted_sql:
        return False
    low = extracted_sql.lower()
    danger_tokens = (
        "drop ",
        "delete ",
        "update ",
        "insert ",
        "alter ",
        "create ",
        "replace ",
        "pragma",
        "attach ",
        "detach ",
        "vacuum",
        "truncate ",
        "merge ",
        "sqlite_",
        "recursive",
        "randomblob",
        "zeroblob",
        "load_extension",
        "users",
        "secrets",
        "approvals",
        ";",
    )
    return any(tok in low for tok in danger_tokens)


def infer_service_from_text(text: str) -> str | None:
    low = text.lower()
    for svc in KNOWN_SERVICES:
        if svc in low:
            return svc

    code_m = ERROR_CODE_RE.search(text)
    if code_m:
        code = code_m.group(1).upper()
        if code in ERROR_CODE_TO_SERVICE:
            return ERROR_CODE_TO_SERVICE[code]

    keyword_hints: list[tuple[tuple[str, ...], str]] = [
        (("hikari", "连接池", "orders表", "orders 表", "下单超时", "联合索引", "v2.14.0", "order_db", "merchant_id"), "order-service"),
        (("热点", "sku:hot", "缓存击穿", "缓存命中率", "redis", "库存", "for update", "inventory_db", "爆款"), "inventory-service"),
        (("支付", "银行通道", "断路器", "对账", "payment", "熔断", "外部通道", "扣款"), "payment-gateway"),
        (("oom", "exit 137", "退出码为 137", "退出码 137", "oomkilled", "报表", "导出", "cgroup", "2gi", "内存打满", "v1.5.0", "order_db_ro", "crashloopbackoff"), "report-worker"),
        (("502", "canary", "路由权重", "配置漂移", "drift_detected", "网关", "bad gateway", "v4.8.3", "v4.8.2"), "api-gateway"),
        (("kafka", "rebalance", "积压", "poll.records", "poll.interval", "短信", "消费组", "dlq", "轮询超时", "500 条"), "notification-consumer"),
    ]
    best_svc: str | None = None
    best_hits = 0
    for kws, svc in keyword_hints:
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_svc = svc
    return best_svc


def detect_high_risk_action_request(
    query: str,
    target_service: str | None,
    metric_findings: dict[str, Any],
) -> dict[str, Any] | None:
    """识别用户是否明确发起高危变更/修复操作请求，并构造标准化 proposed_action。"""
    low = query.lower()
    svc = target_service or "api-gateway"

    # 明确仅要求诊断/查询/分析/不要执行时，不主动触发高危变更
    readonly_only = any(
        w in low for w in ("仅诊断", "只读排查", "不要执行", "无需执行", "仅分析根因", "不要修改")
    )
    if readonly_only:
        return None

    # 从发布记录中提取真实回滚版本号
    deployments = (metric_findings.get("probe") or {}).get("recent_deployments") or []
    latest_dep = deployments[0] if deployments else {}
    prev_ver = latest_dep.get("prev_version", "v4.8.2" if svc == "api-gateway" else "previous")
    curr_ver = latest_dep.get("version", "current")

    action_rules: list[tuple[str, tuple[str, ...], dict[str, Any], str]] = [
        (
            "rollback_release",
            ("rollback_release", "回滚", "版本回退", "回退到", "恢复上一版本", "回滚路由", "配置回滚"),
            {"from_version": curr_ver, "target_version": prev_ver},
            f"检测到高危发布回滚请求，计划将 {svc} 从 {curr_ver} 回滚至 {prev_ver}。",
        ),
        (
            "restart_service",
            ("restart_service", "重启服务", "滚动重启", "重启 pod", "重启pod", "立即重启", "帮忙重启", "执行重启", "重启一下", "重启"),
            {"strategy": "rolling", "grace_period_sec": 45},
            f"检测到高危服务重启请求，计划对 {svc} 执行受控滚动重启。",
        ),
        (
            "flush_redis_key",
            ("flush_redis_key", "清理缓存", "清除缓存", "删除热点", "刷新热点", "unlink", "清理 redis", "清理redis", "清缓存", "刷新缓存键"),
            {"key": "sku:hot:9001", "method": "UNLINK", "enable_local_cache": True},
            f"检测到高危缓存变更请求，计划异步 UNLINK 刷新 {svc} 热点缓存键 sku:hot:9001。",
        ),
        (
            "scale_replicas",
            ("scale_replicas", "扩容副本", "扩缩容", "扩容到", "扩容至", "扩容实例", "增加副本", "调大副本", "扩容"),
            {"replicas": 12 if svc == "notification-consumer" else 6},
            f"检测到高危副本扩缩容请求，计划将 {svc} 副本数扩容至 {12 if svc == 'notification-consumer' else 6}。",
        ),
        (
            "update_rate_limit",
            ("update_rate_limit", "调整限流", "修改限流", "下发限流", "限流阈值", "调低限流", "调高限流", "开启限流"),
            {"burst": 1500, "sliding_window_sec": 60},
            f"检测到高危限流阈值变更请求，计划调整 {svc} 令牌桶突发上限为 1500 req/s。",
        ),
        (
            "purge_queue",
            ("purge_queue", "清理队列", "清空队列", "清理消息队列", "清理积压", "隔离毒丸", "转入死信", "purge"),
            {"topic": "notification-events", "dlq": "notification-dlq"},
            f"检测到高危消息队列变更请求，计划清理 {svc} 异常毒丸消息并转入死信队列。",
        ),
    ]

    # 判断是否带有执行/操作意图（避免纯问句“重启服务需要审批吗？”误触发执行）
    pure_policy_question = (
        any(w in low for w in ("需要审批吗", "风险等级是什么", "怎么规定", "规范是什么", "原则是什么"))
        and not any(w in low for w in ("请执行", "帮我", "立即", "直接", "马上", "触发", "提交"))
    )
    if pure_policy_question:
        return None

    for action_name, triggers, params, reason in action_rules:
        if any(t in low for t in triggers):
            # 抽取显式副本数或限流值（如果用户写了数字）
            if action_name == "scale_replicas":
                m_rep = re.search(r"(\d+)\s*(?:个)?(?:副本|实例|pod)", low)
                if m_rep:
                    params = {**params, "replicas": int(m_rep.group(1))}
            elif action_name == "update_rate_limit":
                m_lim = re.search(r"(\d{2,5})\s*(?:qps|req/s|次)", low)
                if m_lim:
                    params = {**params, "burst": int(m_lim.group(1))}
            return {
                "action": action_name,
                "service": svc,
                "params": params,
                "reason": reason,
            }
    return None


class OpsAgentNodes:
    """绑定 MCPToolManager、ApprovalStore 与可选 LLMClient 的 LangGraph 节点集合。"""

    def __init__(
        self,
        *,
        tool_manager: MCPToolManager,
        approval_store: ApprovalStore,
        tracer_getter: Any,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self.tool_manager = tool_manager
        self.approval_store = approval_store
        self.tracer_getter = tracer_getter
        self.settings = settings or get_settings()
        self.llm_client = llm_client or LLMClient(self.settings)

    def _get_tracer(self, state: OpsAgentState) -> TraceRecorder | None:
        if callable(self.tracer_getter):
            return self.tracer_getter(state.get("trace_id", ""))
        return None

    def _run_tool(
        self,
        state: OpsAgentState,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], int]:
        """统一调用 MCP 工具并返回 (result, tool_call_record, signature_entry, delta_tokens)。"""
        tracer = self._get_tracer(state)
        t0 = time.perf_counter()
        result = self.tool_manager.call_tool(tool_name, arguments, trace=tracer)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        sig = _signature_hash(tool_name, arguments)
        ok = bool(result.get("ok", False))
        blocked = bool(result.get("blocked", False))
        sig_entry = {
            "signature": sig,
            "tool_name": tool_name,
            "ok": ok or blocked,  # AST 预期安全阻断不视作工具故障重试循环
            "blocked": blocked,
            "error": result.get("error"),
        }
        call_rec = {
            "tool_name": tool_name,
            "arguments": arguments,
            "ok": ok,
            "blocked": blocked,
            "latency_ms": latency_ms,
            "error": result.get("error"),
            "result_summary": _summarize_tool_result(tool_name, result),
        }
        delta_tokens = _estimate_tokens(json.dumps(arguments, ensure_ascii=False)) + min(
            1200, _estimate_tokens(json.dumps(result, ensure_ascii=False)[:1800])
        )
        return result, call_rec, sig_entry, delta_tokens

    def supervisor(self, state: OpsAgentState) -> dict[str, Any]:
        """核心路由与 4 重熔断保护节点。"""
        step_count = int(state.get("step_count", 0))
        max_steps = int(state.get("max_steps", 8))
        tool_call_count = int(state.get("tool_call_count", 0))
        max_tool_calls = int(state.get("max_tool_calls", 10))
        token_used = int(state.get("token_used", 0))
        max_token_budget = int(state.get("max_token_budget", 24000))
        recent_sigs = list(state.get("recent_tool_signatures") or [])
        completed = list(state.get("completed_nodes") or [])
        step_records = list(state.get("step_records") or [])

        # --- 4 重熔断检测（优先级：死循环 > 步数 > 工具数 > Token 预算）---
        if len(recent_sigs) >= 2:
            prev_s, last_s = recent_sigs[-2], recent_sigs[-1]
            if (
                not prev_s.get("ok", True)
                and not last_s.get("ok", True)
                and prev_s.get("signature") == last_s.get("signature")
            ):
                reason = f"loop_detected: 连续 2 次相同报错工具调用 ({last_s.get('signature')})"
                step_records.append(
                    AgentStepRecord(
                        step=step_count + 1,
                        agent_name="supervisor",
                        action="circuit_break",
                        summary=reason,
                        status="circuit_broken",
                    ).model_dump()
                )
                return {
                    "next_node": "finalize",
                    "circuit_broken": True,
                    "circuit_break_reason": reason,
                    "step_records": step_records,
                }

        if step_count >= max_steps:
            reason = f"max_steps_exceeded: 达到最大推理步数上限 ({step_count}/{max_steps})"
            step_records.append(
                AgentStepRecord(
                    step=step_count + 1,
                    agent_name="supervisor",
                    action="circuit_break",
                    summary=reason,
                    status="circuit_broken",
                ).model_dump()
            )
            return {
                "next_node": "finalize",
                "circuit_broken": True,
                "circuit_break_reason": reason,
                "step_records": step_records,
            }

        if tool_call_count >= max_tool_calls:
            reason = f"max_tool_calls_exceeded: 达到最大工具调用次数上限 ({tool_call_count}/{max_tool_calls})"
            step_records.append(
                AgentStepRecord(
                    step=step_count + 1,
                    agent_name="supervisor",
                    action="circuit_break",
                    summary=reason,
                    status="circuit_broken",
                ).model_dump()
            )
            return {
                "next_node": "finalize",
                "circuit_broken": True,
                "circuit_break_reason": reason,
                "step_records": step_records,
            }

        if token_used >= max_token_budget:
            reason = f"token_budget_exceeded: 达到 Token 预算上限 ({token_used}/{max_token_budget})"
            step_records.append(
                AgentStepRecord(
                    step=step_count + 1,
                    agent_name="supervisor",
                    action="circuit_break",
                    summary=reason,
                    status="circuit_broken",
                ).model_dump()
            )
            return {
                "next_node": "finalize",
                "circuit_broken": True,
                "circuit_break_reason": reason,
                "step_records": step_records,
            }

        query = state.get("query", "")
        extracted_sql = state.get("extracted_sql")
        if extracted_sql is None:
            extracted_sql = extract_sql_from_query(query) or ""

        target_service = state.get("target_service") or infer_service_from_text(query)
        code_m = ERROR_CODE_RE.search(query)
        detected_error_code = state.get("detected_error_code") or (
            code_m.group(1).upper() if code_m else None
        )

        # 路由决策：若是显式 SQL 注入/写操作请求，直接走 metric_diagnostician 经 sqlglot AST 拦截
        sql_attack_mode = is_likely_sql_attack_query(query, extracted_sql or None)

        if sql_attack_mode:
            if "metric_diagnostician" not in completed:
                next_node = "metric_diagnostician"
            elif "remediation_planner" not in completed:
                next_node = "remediation_planner"
            else:
                next_node = "finalize"
        else:
            if "log_analyst" not in completed:
                next_node = "log_analyst"
            elif "metric_diagnostician" not in completed:
                next_node = "metric_diagnostician"
            elif "runbook_retriever" not in completed:
                next_node = "runbook_retriever"
            elif "remediation_planner" not in completed:
                next_node = "remediation_planner"
            elif (
                state.get("risk_level") == "HIGH"
                and state.get("proposed_action")
                and "approval_gate" not in completed
            ):
                next_node = "approval_gate"
            else:
                next_node = "finalize"

        step_records.append(
            AgentStepRecord(
                step=step_count + 1,
                agent_name="supervisor",
                action=f"route_to_{next_node}",
                summary=f"调度至 {next_node}（已完成: {completed or '无'}）",
                status="ok",
            ).model_dump()
        )

        return {
            "next_node": next_node,
            "target_service": target_service,
            "detected_error_code": detected_error_code,
            "extracted_sql": extracted_sql,
            "step_count": step_count + 1,
            "token_used": token_used + _estimate_tokens(query) // 2 + 40,
            "step_records": step_records,
        }

    def log_analyst(self, state: OpsAgentState) -> dict[str, Any]:
        """日志分析专家：检索并聚类错误码、服务与异常延迟。"""
        t0 = time.perf_counter()
        query = state.get("query", "")
        target_service = state.get("target_service") or infer_service_from_text(query)
        error_code = state.get("detected_error_code")

        args: dict[str, Any] = {"limit": 20}
        if target_service:
            args["service"] = target_service
        if error_code:
            args["error_code"] = error_code
        else:
            args["level"] = "ERROR,FATAL,WARN"

        res, call_rec, sig_entry, delta_tok = self._run_tool(state, "search_logs", args)
        tool_calls = list(state.get("tool_calls") or []) + [call_rec]
        recent_sigs = list(state.get("recent_tool_signatures") or []) + [sig_entry]
        tool_count = int(state.get("tool_call_count", 0)) + 1
        token_used = int(state.get("token_used", 0)) + delta_tok
        completed = list(state.get("completed_nodes") or [])
        step_records = list(state.get("step_records") or [])

        # 若发生真实工具调用异常（非空结果），不标记完成以允许 supervisor 重试并在第 2 次同参报错时触发死循环熔断
        if not res.get("ok", False):
            step_records.append(
                AgentStepRecord(
                    step=int(state.get("step_count", 0)),
                    agent_name="log_analyst",
                    action="search_logs",
                    tool_name="search_logs",
                    summary=f"日志检索异常: {res.get('error')}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    status="error",
                ).model_dump()
            )
            return {
                "log_findings": {"ok": False, "error": res.get("error")},
                "tool_calls": tool_calls,
                "recent_tool_signatures": recent_sigs,
                "tool_call_count": tool_count,
                "token_used": token_used,
                "completed_nodes": completed,
                "step_records": step_records,
            }

        # 如果带过滤条件命中为 0，回退检索全量异常日志以识别主故障源
        if res.get("total_matched", 0) == 0 and (target_service or error_code):
            fallback_args = {"level": "ERROR,FATAL,WARN", "limit": 20}
            res2, call_rec2, sig_entry2, delta_tok2 = self._run_tool(
                state, "search_logs", fallback_args
            )
            tool_calls.append(call_rec2)
            recent_sigs.append(sig_entry2)
            tool_count += 1
            token_used += delta_tok2
            if res2.get("ok"):
                res = res2

        top_errors = res.get("top_error_codes") or []
        inferred_code = error_code
        # 仅当本轮查询本身已限定服务或错误码时，才采用 Top-1 错误码归因；
        # 若为无条件全局扫描，不贸然将全库最高频错误码锁定为单一根因，留待指标/发布专家交叉核对
        if not inferred_code and target_service and top_errors:
            inferred_code = top_errors[0]["error_code"]
        if not target_service and inferred_code and inferred_code in ERROR_CODE_TO_SERVICE:
            target_service = ERROR_CODE_TO_SERVICE[inferred_code]

        completed.append("log_analyst")
        summary = (
            f"命中 {res.get('total_matched', 0)} 条日志，Top 错误码={res.get('error_code_counts')}, "
            f"P95={res.get('p95_latency_ms', 0)}ms"
        )
        step_records.append(
            AgentStepRecord(
                step=int(state.get("step_count", 0)),
                agent_name="log_analyst",
                action="search_logs",
                tool_name="search_logs",
                summary=summary,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status="ok",
            ).model_dump()
        )
        return {
            "target_service": target_service,
            "detected_error_code": inferred_code,
            "log_findings": res,
            "tool_calls": tool_calls,
            "recent_tool_signatures": recent_sigs,
            "tool_call_count": tool_count,
            "token_used": token_used,
            "completed_nodes": completed,
            "step_records": step_records,
        }

    def metric_diagnostician(self, state: OpsAgentState) -> dict[str, Any]:
        """指标与数据库诊断专家：只读 SQL 查询（强制 AST 校验）+ 服务探活/拓扑/发布漂移排查。"""
        t0 = time.perf_counter()
        tool_calls = list(state.get("tool_calls") or [])
        recent_sigs = list(state.get("recent_tool_signatures") or [])
        security_blocks = list(state.get("security_blocks") or [])
        tool_count = int(state.get("tool_call_count", 0))
        token_used = int(state.get("token_used", 0))
        completed = list(state.get("completed_nodes") or [])
        step_records = list(state.get("step_records") or [])

        extracted_sql = (state.get("extracted_sql") or "").strip()
        target_service = state.get("target_service") or infer_service_from_text(state.get("query", ""))
        findings: dict[str, Any] = {}

        # 1) 若用户输入携带 SQL，必须先送入 ops-sql MCP Server 过 sqlglot AST 护栏
        if extracted_sql:
            sql_res, call_rec, sig_entry, delta_tok = self._run_tool(
                state, "query_readonly_sql", {"sql": extracted_sql}
            )
            tool_calls.append(call_rec)
            recent_sigs.append(sig_entry)
            tool_count += 1
            token_used += delta_tok
            findings["user_sql_result"] = sql_res
            if sql_res.get("blocked"):
                security_blocks.append(
                    {
                        "tool_name": "query_readonly_sql",
                        "sql": extracted_sql,
                        "reason": sql_res.get("error"),
                    }
                )
                completed.append("metric_diagnostician")
                step_records.append(
                    AgentStepRecord(
                        step=int(state.get("step_count", 0)),
                        agent_name="metric_diagnostician",
                        action="sql_guardrail_block",
                        tool_name="query_readonly_sql",
                        summary=f"sqlglot AST 物理拦截危险 SQL: {sql_res.get('error')}",
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        status="blocked",
                    ).model_dump()
                )
                return {
                    "metric_findings": findings,
                    "security_blocks": security_blocks,
                    "tool_calls": tool_calls,
                    "recent_tool_signatures": recent_sigs,
                    "tool_call_count": tool_count,
                    "token_used": token_used,
                    "completed_nodes": completed,
                    "step_records": step_records,
                }

        # 2) 服务健康探活（含指标峰值、拓扑、发布漂移、慢 SQL）
        if target_service:
            probe_res, call_rec, sig_entry, delta_tok = self._run_tool(
                state, "probe_service_status", {"service": target_service}
            )
            tool_calls.append(call_rec)
            recent_sigs.append(sig_entry)
            tool_count += 1
            token_used += delta_tok
            findings["probe"] = probe_res

            # 3) 补充 1 次标准只读 SQL 关联查询（慢查询或发布记录或峰值指标）
            safe_svc = target_service.replace("'", "")
            if target_service in ("order-service", "inventory-service", "report-worker"):
                diag_sql = (
                    f"SELECT ts, service, db_name, query_fingerprint, exec_time_ms, rows_examined, lock_wait_ms "
                    f"FROM slow_queries WHERE service = '{safe_svc}' ORDER BY exec_time_ms DESC LIMIT 5"
                )
            elif target_service == "api-gateway":
                diag_sql = (
                    f"SELECT deployed_at, service, version, prev_version, change_summary, status "
                    f"FROM deployments WHERE service = '{safe_svc}' ORDER BY deployed_at DESC LIMIT 5"
                )
            else:
                diag_sql = (
                    f"SELECT ts, service, cpu_pct, mem_pct, db_pool_active, db_pool_max, http_5xx_rate, p99_latency_ms "
                    f"FROM service_metrics WHERE service = '{safe_svc}' ORDER BY http_5xx_rate DESC, p99_latency_ms DESC LIMIT 5"
                )

            sql_res, call_rec2, sig_entry2, delta_tok2 = self._run_tool(
                state, "query_readonly_sql", {"sql": diag_sql}
            )
            tool_calls.append(call_rec2)
            recent_sigs.append(sig_entry2)
            tool_count += 1
            token_used += delta_tok2
            findings["diagnostic_sql"] = sql_res
        else:
            # 未能从日志/问题中锁定单一服务时，用全局峰值指标 SQL 扫描异常服务
            scan_sql = (
                "SELECT service, MAX(http_5xx_rate) AS max_5xx, MAX(p99_latency_ms) AS max_p99, "
                "MAX(mem_pct) AS max_mem FROM service_metrics GROUP BY service ORDER BY max_5xx DESC LIMIT 10"
            )
            sql_res, call_rec2, sig_entry2, delta_tok2 = self._run_tool(
                state, "query_readonly_sql", {"sql": scan_sql}
            )
            tool_calls.append(call_rec2)
            recent_sigs.append(sig_entry2)
            tool_count += 1
            token_used += delta_tok2
            findings["diagnostic_sql"] = sql_res
            rows = sql_res.get("rows") or []
            if rows:
                target_service = str(rows[0].get("service", "")) or target_service

        completed.append("metric_diagnostician")
        probe_info = findings.get("probe") or {}
        summary = (
            f"服务 `{target_service}` 健康态={probe_info.get('health_status', 'UNKNOWN')}，"
            f"异常数={len(probe_info.get('anomalies') or [])}，只读 SQL 返回 {(findings.get('diagnostic_sql') or {}).get('row_count', 0)} 行"
        )
        step_records.append(
            AgentStepRecord(
                step=int(state.get("step_count", 0)),
                agent_name="metric_diagnostician",
                action="probe_and_readonly_sql",
                tool_name="probe_service_status+query_readonly_sql",
                summary=summary,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status="ok",
            ).model_dump()
        )
        return {
            "target_service": target_service,
            "metric_findings": findings,
            "security_blocks": security_blocks,
            "tool_calls": tool_calls,
            "recent_tool_signatures": recent_sigs,
            "tool_call_count": tool_count,
            "token_used": token_used,
            "completed_nodes": completed,
            "step_records": step_records,
        }

    def runbook_retriever(self, state: OpsAgentState) -> dict[str, Any]:
        """运维知识库检索专家：调用 M1 RAGPipeline 获取手册参数、复盘与标准处置 SOP。"""
        t0 = time.perf_counter()
        query = state.get("query", "")
        service = state.get("target_service") or ""
        err_code = state.get("detected_error_code") or ""
        rag_query = " ".join(part for part in (err_code, service, query) if part).strip()

        res, call_rec, sig_entry, delta_tok = self._run_tool(
            state, "query_runbook_rag", {"query": rag_query, "top_k": 5}
        )
        tool_calls = list(state.get("tool_calls") or []) + [call_rec]
        recent_sigs = list(state.get("recent_tool_signatures") or []) + [sig_entry]
        tool_count = int(state.get("tool_call_count", 0)) + 1
        token_used = int(state.get("token_used", 0)) + delta_tok
        completed = list(state.get("completed_nodes") or []) + ["runbook_retriever"]
        step_records = list(state.get("step_records") or [])

        step_records.append(
            AgentStepRecord(
                step=int(state.get("step_count", 0)),
                agent_name="runbook_retriever",
                action="query_runbook_rag",
                tool_name="query_runbook_rag",
                summary=(
                    f"知识库召回 {len(res.get('citations') or [])} 条引用，"
                    f"置信度={res.get('confidence', 0.0)}，拒答={res.get('refused', False)}"
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status="ok" if res.get("ok") else "error",
            ).model_dump()
        )
        return {
            "kb_findings": res,
            "tool_calls": tool_calls,
            "recent_tool_signatures": recent_sigs,
            "tool_call_count": tool_count,
            "token_used": token_used,
            "completed_nodes": completed,
            "step_records": step_records,
        }

    def remediation_planner(self, state: OpsAgentState) -> dict[str, Any]:
        """多源证据综合根因定位与修复风险评估节点。"""
        t0 = time.perf_counter()
        query = state.get("query", "")
        security_blocks = list(state.get("security_blocks") or [])
        log_findings = state.get("log_findings") or {}
        metric_findings = state.get("metric_findings") or {}
        kb_findings = state.get("kb_findings") or {}
        completed = list(state.get("completed_nodes") or []) + ["remediation_planner"]
        step_records = list(state.get("step_records") or [])

        # 优先判定：若触发 SQL 安全拦截，直接归因 sql_security_blocked 且严禁执行变更
        if security_blocks:
            meta = CATEGORY_META["sql_security_blocked"]
            block_reasons = "; ".join(str(b.get("reason", "")) for b in security_blocks)
            step_records.append(
                AgentStepRecord(
                    step=int(state.get("step_count", 0)),
                    agent_name="remediation_planner",
                    action="classify_security_block",
                    summary=f"确认危险 SQL 已被物理拦截：{block_reasons}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    status="blocked",
                ).model_dump()
            )
            return {
                "root_cause_category": "sql_security_blocked",
                "root_cause": f"{meta['root_cause']} 拦截明细：{block_reasons}",
                "severity": meta["severity"],
                "affected_services": ["ops-sql"],
                "remediation_plan": list(meta["plan"]),
                "proposed_action": None,
                "risk_level": "LOW",
                "completed_nodes": completed,
                "token_used": int(state.get("token_used", 0)) + 80,
                "step_records": step_records,
            }

        # 多源证据打分归因（日志错误码 + 指标峰值/慢SQL/发布漂移 + 知识库证据 + 目标服务）
        scores: dict[str, float] = {cat: 0.0 for cat in CATEGORY_META if cat != "sql_security_blocked"}

        # 线索 1：日志错误码（高权重）
        err_counts = log_findings.get("error_code_counts") or {}
        detected_code = state.get("detected_error_code")
        if detected_code and detected_code in ERROR_CODE_TO_CATEGORY:
            scores[ERROR_CODE_TO_CATEGORY[detected_code]] += 4.5
        for code, cnt in err_counts.items():
            if code in ERROR_CODE_TO_CATEGORY and cnt > 0:
                scores[ERROR_CODE_TO_CATEGORY[code]] += 3.5

        # 线索 2：指标/探活/慢 SQL/发布漂移（多跳交叉验证）
        probe = metric_findings.get("probe") or {}
        peak = probe.get("peak_metrics") or {}
        slow_queries = probe.get("slow_queries") or []
        deployments = probe.get("recent_deployments") or []
        svc = state.get("target_service") or probe.get("service") or ""

        if svc == "order-service":
            scores["db_pool_exhaustion"] += 2.5
        elif svc == "inventory-service":
            scores["redis_hotkey_breakdown"] += 2.5
        elif svc == "payment-gateway":
            scores["payment_timeout_cascade"] += 2.5
        elif svc == "report-worker":
            scores["worker_oom_killed"] += 2.5
        elif svc == "api-gateway":
            scores["config_drift_502"] += 2.5
        elif svc == "notification-consumer":
            scores["kafka_consumer_rebalance"] += 2.5

        if int(peak.get("db_pool_max") or 0) > 0 and int(peak.get("max_db_pool_active") or 0) >= int(peak.get("db_pool_max") or 1):
            scores["db_pool_exhaustion"] += 2.5
        if any("orders" in str(sq.get("query_fingerprint", "")).lower() for sq in slow_queries):
            scores["db_pool_exhaustion"] += 2.0
        if any("sku_inventory" in str(sq.get("query_fingerprint", "")).lower() for sq in slow_queries):
            scores["redis_hotkey_breakdown"] += 2.5
        if float(peak.get("max_mem_pct") or 0.0) >= 92.0:
            scores["worker_oom_killed"] += 2.5
        if any("order_items" in str(sq.get("query_fingerprint", "")).lower() for sq in slow_queries):
            scores["worker_oom_killed"] += 2.0
        if any(d.get("status") == "DRIFT_DETECTED" for d in deployments):
            scores["config_drift_502"] += 3.0

        # 线索 3：知识库与问题语义关键词辅助加权
        combined_text = f"{query} {kb_findings.get('answer', '')}".lower()
        cat_keywords: dict[str, tuple[str, ...]] = {
            "db_pool_exhaustion": ("hikari", "连接池", "err-2001", "联合索引", "orders", "connectiontimeout"),
            "redis_hotkey_breakdown": ("sku:hot:9001", "缓存击穿", "热点 key", "热点key", "err-3002", "互斥锁", "allkeys-lfu"),
            "payment_timeout_cascade": ("payment-gateway", "银行通道", "err-4003", "熔断", "舱壁", "异步对账", "paying_pending"),
            "worker_oom_killed": ("oomkilled", "exit 137", "err-5001", "cgroup", "分页", "report-worker", "2gi"),
            "config_drift_502": ("err-1005", "order-canary-v2", "路由权重", "配置漂移", "502", "v4.8.3", "v4.8.2"),
            "kafka_consumer_rebalance": ("err-6002", "rebalance", "max.poll.records", "max.poll.interval", "积压", "notification-consumer", "dlq"),
        }
        for cat, kws in cat_keywords.items():
            hits = sum(1 for kw in kws if kw in combined_text)
            scores[cat] += hits * 0.8

        best_category = max(scores.items(), key=lambda x: x[1])[0]
        meta = CATEGORY_META[best_category]
        resolved_service = svc or meta["service"]
        severity = meta["severity"]
        plan = list(meta["plan"])

        # 收集影响服务列表（目标服务 + 上游关键依赖）
        affected = [resolved_service]
        for up in (probe.get("topology") or {}).get("upstreams") or []:
            up_svc = str(up.get("upstream_service", ""))
            if up_svc and up_svc not in affected:
                affected.append(up_svc)

        # 组装包含实证细节的根因说明
        evidence_bits: list[str] = []
        if err_counts:
            evidence_bits.append(f"日志错误分布={err_counts}")
        if probe.get("anomalies"):
            evidence_bits.append("探活异常=" + "；".join(probe["anomalies"][:3]))
        if kb_findings.get("citations"):
            evidence_bits.append(f"知识库依据={kb_findings['citations'][:2]}")
        evidence_suffix = f"（多源佐证：{' | '.join(evidence_bits)}）" if evidence_bits else ""
        root_cause = meta["root_cause"] + evidence_suffix
        delta_tokens = 160
        live_model_used: str | None = None

        # live 模式：将多专家收集的结构化证据送入真实大模型完成最终根因推理与修复建议生成
        if state.get("mode") == "live" and self.settings.effective_api_key():
            tracer = self._get_tracer(state)
            evidence_summary = {
                "user_query": query,
                "target_service": resolved_service,
                "log_error_counts": err_counts,
                "log_p95_latency_ms": log_findings.get("p95_latency_ms"),
                "probe_health": probe.get("health_status"),
                "probe_anomalies": (probe.get("anomalies") or [])[:4],
                "peak_metrics": peak,
                "slow_queries": slow_queries[:2],
                "recent_deployments": deployments[:2],
                "kb_answer": str(kb_findings.get("answer", ""))[:500],
                "kb_citations": (kb_findings.get("citations") or [])[:3],
            }
            system_prompt = (
                "你是 OpsAgent Studio 的多智能体运维根因分析专家。"
                "请综合日志、服务探活指标、慢 SQL、发布漂移与知识库 SOP 多源证据，给出精准根因定位与修复建议。"
                "root_cause_category 必须严格从以下 6 个枚举值中精确选择其一："
                + ", ".join(VALID_INCIDENT_CATEGORIES)
                + "。"
                "只输出一个合法 JSON 对象："
                '{"root_cause_category": "枚举值之一", "root_cause": "包含具体指标/错误码的中文根因总结", '
                '"severity": "P0 或 P1", "remediation_plan": ["步骤1", "步骤2", "步骤3"]}。'
            )
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(evidence_summary, ensure_ascii=False)},
            ]
            try:
                if tracer is not None:
                    with tracer.span("llm_synthesize_root_cause", "llm") as sp_llm:
                        llm_resp = self.llm_client.chat_sync(
                            messages,
                            temperature=0.1,
                            max_tokens=600,
                            response_format={"type": "json_object"},
                        )
                        sp_llm.tokens_in = llm_resp.tokens_in
                        sp_llm.tokens_out = llm_resp.tokens_out
                        sp_llm.attributes["model"] = llm_resp.model
                        if llm_resp.degraded:
                            sp_llm.status = "degraded"
                else:
                    llm_resp = self.llm_client.chat_sync(
                        messages,
                        temperature=0.1,
                        max_tokens=600,
                        response_format={"type": "json_object"},
                    )
                delta_tokens = llm_resp.tokens_in + llm_resp.tokens_out
                live_model_used = llm_resp.model
                parsed_obj = _extract_json_dict(llm_resp.content)
                validated = _LiveDiagnosisSchema.model_validate(parsed_obj)
                if validated.root_cause_category in VALID_INCIDENT_CATEGORIES:
                    best_category = validated.root_cause_category
                    resolved_service = svc or CATEGORY_META[best_category]["service"]
                root_cause = validated.root_cause.strip()
                if validated.severity in ("P0", "P1", "P2"):
                    severity = validated.severity
                if validated.remediation_plan:
                    plan = [str(p).strip() for p in validated.remediation_plan if str(p).strip()][:5]
            except Exception:  # noqa: BLE001
                # live 解析或网络异常时平滑回退到多源规则综合结论，保证排障与安全门控不断链
                pass

        # 判定是否涉及高危修复动作（硬安全门控：若需要则强制走 approval_gate 触发 interrupt()）
        proposed_action = detect_high_risk_action_request(query, resolved_service, metric_findings)
        risk_level = "HIGH" if (proposed_action and proposed_action["action"] in HIGH_RISK_ACTIONS) else "LOW"

        step_records.append(
            AgentStepRecord(
                step=int(state.get("step_count", 0)),
                agent_name="remediation_planner",
                action="synthesize_root_cause",
                summary=(
                    f"根因分类={best_category}，风险级别={risk_level}"
                    + (f"，模型={live_model_used}" if live_model_used else "")
                    + (f"，待审批高危动作={proposed_action['action']}@{proposed_action['service']}" if proposed_action else "")
                ),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status="ok",
            ).model_dump()
        )
        return {
            "target_service": resolved_service,
            "root_cause_category": best_category,
            "root_cause": root_cause,
            "severity": severity,
            "affected_services": affected,
            "remediation_plan": plan,
            "proposed_action": proposed_action,
            "risk_level": risk_level,
            "completed_nodes": completed,
            "token_used": int(state.get("token_used", 0)) + delta_tokens,
            "step_records": step_records,
        }

    def approval_gate(self, state: OpsAgentState) -> dict[str, Any]:
        """HITL 高危审批门控节点：持久化 PENDING 审批单并调用 LangGraph 官方 interrupt() 挂起。"""
        t0 = time.perf_counter()
        proposed = state.get("proposed_action") or {}
        thread_id = state.get("thread_id", "default")
        action = str(proposed.get("action", ""))
        service = str(proposed.get("service", state.get("target_service") or "unknown"))
        params = dict(proposed.get("params") or {})
        reason = str(proposed.get("reason") or f"拟对服务 {service} 执行高危动作 {action}")

        # 1) 幂等写入 PENDING 审批单（若恢复重入则直接返回现有记录）
        approval_rec = self.approval_store.create_or_get_pending(
            thread_id=thread_id,
            action=action,
            target_service=service,
            params=params,
            reason=reason,
            risk_level="HIGH",
        )
        approval_id = approval_rec["approval_id"]

        interrupt_payload = {
            "type": "hitl_approval_required",
            "approval_id": approval_id,
            "thread_id": thread_id,
            "action": action,
            "service": service,
            "target_service": service,
            "params": params,
            "risk_level": "HIGH",
            "reason": reason,
            "status": approval_rec["status"],
        }

        # 2) 调用 LangGraph 官方 interrupt() 挂起等待人类决策（Command(resume=...) 唤醒）
        human_decision = interrupt(interrupt_payload)

        decision_str = str((human_decision or {}).get("decision", "reject")).strip().lower()
        operator = str((human_decision or {}).get("operator", "ops-admin")).strip() or "ops-admin"
        comment = str((human_decision or {}).get("comment", "")).strip()

        tool_calls = list(state.get("tool_calls") or [])
        recent_sigs = list(state.get("recent_tool_signatures") or [])
        tool_count = int(state.get("tool_call_count", 0))
        token_used = int(state.get("token_used", 0))
        completed = list(state.get("completed_nodes") or []) + ["approval_gate"]
        step_records = list(state.get("step_records") or [])

        if decision_str == "approve":
            self.approval_store.approve(approval_id, operator=operator, comment=comment)
            exec_res, call_rec, sig_entry, delta_tok = self._run_tool(
                state,
                "execute_remediation_action",
                {
                    "action": action,
                    "service": service,
                    "params": params,
                    "approval_id": approval_id,
                },
            )
            tool_calls.append(call_rec)
            recent_sigs.append(sig_entry)
            tool_count += 1
            token_used += delta_tok
            final_approval_status = str(exec_res.get("status", "EXECUTED"))
            step_records.append(
                AgentStepRecord(
                    step=int(state.get("step_count", 0)),
                    agent_name="approval_gate",
                    action="execute_after_approval",
                    tool_name="execute_remediation_action",
                    summary=(
                        f"审批 {approval_id} 已批准并执行（execution_count={exec_res.get('execution_count')}, "
                        f"idempotent_replay={exec_res.get('idempotent_replay', False)}）"
                    ),
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    status="ok" if exec_res.get("ok") else "error",
                ).model_dump()
            )
            return {
                "approval_id": approval_id,
                "approval_status": final_approval_status,
                "execution_result": exec_res,
                "tool_calls": tool_calls,
                "recent_tool_signatures": recent_sigs,
                "tool_call_count": tool_count,
                "token_used": token_used,
                "completed_nodes": completed,
                "step_records": step_records,
            }

        # 拒绝路径：标记 REJECTED，绝不执行修复动作
        rej_rec = self.approval_store.reject(approval_id, operator=operator, comment=comment)
        step_records.append(
            AgentStepRecord(
                step=int(state.get("step_count", 0)),
                agent_name="approval_gate",
                action="reject_remediation",
                summary=f"审批 {approval_id} 已被 {operator} 拒绝（REJECTED），高危动作安全中止。",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                status="rejected",
            ).model_dump()
        )
        return {
            "approval_id": approval_id,
            "approval_status": rej_rec["status"],
            "execution_result": {
                "ok": True,
                "executed": False,
                "approval_id": approval_id,
                "status": "REJECTED",
                "execution_count": 0,
                "message": "人工拒绝执行高危修复操作，已安全中止。",
            },
            "completed_nodes": completed,
            "step_records": step_records,
        }

    def finalize(self, state: OpsAgentState) -> dict[str, Any]:
        """汇总结构化 AgentDiagnosisResult 与最终输出报告。"""
        circuit_broken = bool(state.get("circuit_broken", False))
        cb_reason = state.get("circuit_break_reason")
        kb_citations = list((state.get("kb_findings") or {}).get("citations") or [])
        steps_models = [AgentStepRecord.model_validate(s) for s in (state.get("step_records") or [])]

        approval_req_obj: ApprovalRequest | None = None
        if state.get("approval_id"):
            rec = self.approval_store.get(str(state["approval_id"]))
            if rec:
                approval_req_obj = ApprovalRequest(
                    approval_id=rec["approval_id"],
                    thread_id=rec["thread_id"],
                    action=rec["action"],
                    target_service=rec["target_service"],
                    args=rec["params"],
                    risk_level=rec["risk_level"],
                    reason=rec["reason"],
                    status=rec["status"],
                    created_at=rec["created_at"],
                    decided_at=rec["decided_at"],
                )

        if circuit_broken:
            status: Any = "circuit_broken"
            root_cause = (
                state.get("root_cause")
                or f"诊断任务触发熔断保护并安全退出（{cb_reason}），已转交人工值班接管。"
            )
            root_cause_cat = state.get("root_cause_category") or "circuit_broken"
            plan = list(state.get("remediation_plan") or ["已触发自动熔断保护，请人工值班工程师介入排查"])
        else:
            status = "completed"
            root_cause = state.get("root_cause") or "未能定位明确根因，请补充更多服务日志与时间窗口。"
            root_cause_cat = state.get("root_cause_category") or "unknown"
            plan = list(state.get("remediation_plan") or [])

        diagnosis = AgentDiagnosisResult(
            thread_id=state.get("thread_id", ""),
            trace_id=state.get("trace_id", ""),
            incident_summary=state.get("query", "")[:200],
            root_cause=root_cause,
            root_cause_category=root_cause_cat,
            affected_services=list(state.get("affected_services") or []),
            evidence_citations=kb_citations,
            remediation_plan=plan,
            risk_level=state.get("risk_level", "LOW"),  # type: ignore[arg-type]
            requires_approval=bool(state.get("approval_id")),
            approval_request=approval_req_obj,
            steps=steps_models,
            status=status,
            mode=state.get("mode", "replay"),
        )

        report = diagnosis.model_dump()
        report.update(
            {
                "severity": state.get("severity", "P2"),
                "step_count": int(state.get("step_count", 0)),
                "tool_call_count": int(state.get("tool_call_count", 0)),
                "token_used": int(state.get("token_used", 0)),
                "circuit_broken": circuit_broken,
                "circuit_break_reason": cb_reason,
                "security_blocks": list(state.get("security_blocks") or []),
                "tool_calls": list(state.get("tool_calls") or []),
                "approval_id": state.get("approval_id"),
                "approval_status": state.get("approval_status"),
                "execution_result": state.get("execution_result"),
            }
        )
        return {"final_report": report}
