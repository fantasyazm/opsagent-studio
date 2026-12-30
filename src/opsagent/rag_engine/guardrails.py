"""RAG 上下文工程与防幻觉护栏：意图路由、Query 改写、多轮滑窗压缩、拒答门控与 Citation 校验。"""

from __future__ import annotations

import re
from typing import Any

from opsagent.core.schemas import RetrievedChunk
from opsagent.rag_engine.retriever import TECH_TOKEN_RE, tokenize_for_bm25

OUT_OF_SCOPE_PATTERNS = (
    "天气", "菜谱", "做饭", "炒菜", "股票", "涨跌", "电影", "旅游", "机票", "酒店",
    "年假", "请假", "报销", "差旅", "公积金", "食堂", "工资", "考勤", "面试题",
    "足球", "篮球", "NBA", "世界杯", "星座", "占卜", "写一首诗", "讲个笑话",
)

QUERY_EXPANSION_RULES: list[tuple[tuple[str, ...], str]] = [
    (("连接池满", "取不到连接"), "HikariCP maximumPoolSize connectionTimeout"),
    (("缓存击穿", "热点key", "热点 key"), "hotkey_qps_threshold 互斥锁 本地二级缓存"),
    (("消费积压", "再平衡"), "max.poll.interval.ms max.poll.records"),
    (("支付雪崩", "银行通道超时"), "payment-gateway 熔断 舱壁隔离"),
    (("只读sql", "sql注入"), "SELECT LIMIT 200 AST 白名单"),
    (("高危操作", "人工确认"), "HITL HIGH interrupt approval_id"),
    (("优雅停机", "下线502"), "terminationGracePeriodSeconds preStop"),
]

# 知识库中实际不存在的外部技术栈/无关实体关键词（用于识别运维邻近超纲题）
UNSUPPORTED_TECH_TERMS = (
    "mongodb", "oplog", "clickhouse", "mergetree", "elasticsearch", "logstash",
    "kibana", "rabbitmq", "erlang", "etcd", "raft", "istio", "cilium",
    "flink", "spark", "hadoop", "hdfs", "hive", "doris", "tidb", "oceanbase",
    "oracle", "rac", "mssql", "cassandra", "scylladb", "memcached", "consul",
    "zookeeper", "pulsar", "rocketmq", "ceph", "minio", "glusterfs",
    "terraform", "ansible", "jenkins", "argocd", "harbor", "vault",
    "sap", "salesforce", "wechat", "alipay", "windows server", "active directory",
)

# 精确错误码正则（覆盖 3~5 位错误码，拦截 ERR-999 / ERR-9999 / ERR-12345 等未定义错误码）
EXPLICIT_ERR_CODE_RE = re.compile(r"\bERR[-_]\d{3,5}\b", flags=re.IGNORECASE)

# 查询中显式出现的特定技术配置参数/命令标识符正则
SNAKE_CASE_PARAM_RE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
CAMEL_CASE_PARAM_RE = re.compile(r"\b[a-z][a-z0-9]{1,}[A-Z][A-Za-z0-9]{2,}\b")
DOTTED_PARAM_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9_-]*(?:\.[a-zA-Z][a-zA-Z0-9_-]*)+\b")
_VERSION_NUM_RE = re.compile(r"v?\d+(?:\.\d+)+", flags=re.IGNORECASE)
_UPPER_CMD_RE = re.compile(r"\b[A-Z][A-Z0-9_]{3,}\b")
_EXPLICIT_PARAM_RE = re.compile(r"[A-Za-z_]{5,}\.[A-Za-z_]{2,}|[a-z]+_[a-z]+")

# 特定运维/数据库/缓存命令词（仅当在查询中显式以独立英文词出现且知识库未命中时拒答）
SPECIFIC_COMMAND_KEYWORDS: frozenset[str] = frozenset(
    {
        "MIGRATE",
        "FLUSHALL",
        "FLUSHDB",
        "BGSAVE",
        "BGREWRITEAOF",
        "SLAVEOF",
        "REPLICAOF",
        "EVALSHA",
        "SWAPDB",
        "RESTORE",
        "DUMP",
        "PFADD",
        "XGROUP",
        "VACUUM",
        "REINDEX",
        "CLUSTER",
        "EXPLAIN",
        "SHUTDOWN",
    }
)


def extract_specific_tech_identifiers(query: str) -> list[str]:
    """从查询中抽取显式技术配置参数名（snake_case / camelCase / dotted）与特定命令标识符。"""
    found: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            found.append(tok)

    for m in DOTTED_PARAM_RE.findall(query):
        # 排除版本号（如 v2.14.0）或纯数字小数
        if _VERSION_NUM_RE.fullmatch(m):
            continue
        _add(m)
    for m in SNAKE_CASE_PARAM_RE.findall(query):
        _add(m)
    for m in CAMEL_CASE_PARAM_RE.findall(query):
        _add(m)
    for m in _UPPER_CMD_RE.findall(query):
        if m in SPECIFIC_COMMAND_KEYWORDS:
            _add(m)
    return found


def classify_intent(query: str) -> str:
    """将用户问题路由至 4 类意图：`out_of_scope` / `table_spec` / `troubleshooting` / `runbook_lookup`。"""
    q_low = query.lower()
    if any(kw in q_low for kw in OUT_OF_SCOPE_PATTERNS):
        return "out_of_scope"
    if any(kw in q_low for kw in ("err-", "错误码", "推荐值", "红线", "阈值", "参数", "配置值", "基线", "级别", "重试策略", "表")):
        return "table_spec"
    if any(kw in q_low for kw in ("排查", "故障", "雪崩", "报错", "飙升", "耗尽", "积压", "oom", "502", "504", "回滚", "复盘", "根因", "止血")):
        return "troubleshooting"
    return "runbook_lookup"


def compress_history(
    history: list[dict[str, str]] | None,
    *,
    max_chars: int = 1200,
    max_turns: int = 6,
) -> dict[str, Any]:
    """多轮对话历史滑窗压缩：优先保留最近轮次并严格遵守字符预算。"""
    if not history:
        return {"messages": [], "dropped_turns": 0, "total_chars": 0}

    normalized = [
        {"role": str(m.get("role", "user")), "content": str(m.get("content", "")).strip()}
        for m in history
        if str(m.get("content", "")).strip()
    ]
    recent = normalized[-max_turns:]
    dropped = max(0, len(normalized) - len(recent))

    kept_reversed: list[dict[str, str]] = []
    used_chars = 0
    for msg in reversed(recent):
        content = msg["content"]
        # 单条消息过长时按预算截断保留首尾核心信息
        budget_left = max_chars - used_chars
        if budget_left <= 40:
            dropped += 1
            continue
        if len(content) > budget_left:
            head = max(20, budget_left // 2 - 4)
            tail = max(12, budget_left - head - 5)
            content = content[:head] + " ... " + content[-tail:]
        kept_reversed.append({"role": msg["role"], "content": content})
        used_chars += len(content)

    kept = list(reversed(kept_reversed))
    return {
        "messages": kept,
        "dropped_turns": dropped,
        "total_chars": used_chars,
    }


def rewrite_query(
    query: str,
    history: list[dict[str, str]] | None = None,
    *,
    max_history_chars: int = 800,
) -> str:
    """结合多轮滑窗上下文与运维同义词库改写检索查询。"""
    base = query.strip()
    if not base:
        return base

    q_low = base.lower()
    expansions: list[str] = []

    # 1) 多轮指代补全（如“它应该怎么处理”“这个参数怎么生效”）
    if history and any(p in base for p in ("它", "这个", "该错误", "上述", "那个", "继续")):
        compressed = compress_history(history, max_chars=max_history_chars, max_turns=4)
        for msg in reversed(compressed["messages"]):
            if msg["role"] == "user":
                codes = TECH_TOKEN_RE.findall(msg["content"])
                if codes:
                    expansions.extend(codes[:3])
                else:
                    expansions.append(msg["content"][:40])
                break

    # 2) 仅当问题中不含明确 ERR-xxx 错误码且不含长英文参数名时，做轻量领域同义词扩展，避免冲淡精准词
    has_explicit_identifier = bool(
        EXPLICIT_ERR_CODE_RE.search(base) or _EXPLICIT_PARAM_RE.search(base)
    )
    if not has_explicit_identifier:
        for triggers, add_terms in QUERY_EXPANSION_RULES:
            if any(t in q_low for t in triggers):
                for term in add_terms.split():
                    if term.lower() not in q_low:
                        expansions.append(term)

    if not expansions:
        return base
    # 去重保序，最多补 4 个高信噪比扩展词
    uniq = list(dict.fromkeys(expansions))
    return f"{base} " + " ".join(uniq[:4])


def should_refuse(
    query: str,
    intent: str,
    retrieved: list[RetrievedChunk],
    *,
    min_evidence_score: float = 0.32,
) -> tuple[bool, str | None]:
    """低置信度与超纲拒答门控：宁可保守拒答，绝不无据编造。"""
    if intent == "out_of_scope":
        return True, "问题属于非运维知识库范围（out_of_scope），无法提供可靠依据。"

    q_low = query.lower()
    # 若问题显式询问知识库未收录的外部中间件/系统，直接校验是否真有命中
    for unsupported in UNSUPPORTED_TECH_TERMS:
        if unsupported in q_low:
            any_mention = any(
                unsupported in r.chunk.parent_content.lower()
                for r in retrieved[:3]
            )
            if not any_mention:
                return True, f"知识库未收录关于 `{unsupported}` 的运维文档或参数规范，拒绝无据推测。"

    if not retrieved:
        return True, "未在知识库中检索到任何相关文档片段。"

    top = retrieved[0]
    top_score = top.rerank_score if top.rerank_score > 0 else top.dense_score
    if top_score < min_evidence_score:
        return True, f"最高证据相关性得分 {top_score:.3f} 低于安全阈值 {min_evidence_score:.2f}。"

    # 精确错误码与特定技术参数/命令存在性硬校验：仅当问题包含显式标识符时才拼接 Top-5 上下文
    explicit_err_codes = EXPLICIT_ERR_CODE_RE.findall(query)
    specific_idents = extract_specific_tech_identifiers(query)
    if explicit_err_codes or specific_idents:
        joined_top = "\n".join(
            f"{r.chunk.section}\n{r.chunk.content}\n{r.chunk.parent_content}"
            for r in retrieved[:5]
        ).lower()
        for code in explicit_err_codes:
            pattern = rf"(?<![a-z0-9]){re.escape(code.lower())}(?![a-z0-9])"
            if not re.search(pattern, joined_top):
                return True, f"知识库中未定义错误码 `{code.upper()}`，拒绝编造解释。"
        for ident in specific_idents:
            pattern = rf"(?<![a-z0-9_]){re.escape(ident.lower())}(?![a-z0-9_])"
            if not re.search(pattern, joined_top):
                return True, f"知识库未收录特定配置参数或命令 `{ident}` 的相关规范，拒绝无据推测。"

    # 关键技术实词交叉支撑校验（防止无关运维问题靠泛词混过阈值）
    # 仅在分数处于保守区间 (< min_evidence_score + 0.14) 时才需要分词计算重合率，高分证据直接放行
    if top_score < min_evidence_score + 0.14:
        q_token_set = {t for t in tokenize_for_bm25(query) if len(t) >= 2}
        if q_token_set:
            top_text = "\n".join(
                f"{r.chunk.section} {r.chunk.parent_content}" for r in retrieved[:2]
            ).lower()
            overlap_ratio = sum(1 for t in q_token_set if t in top_text) / len(q_token_set)
            if overlap_ratio < 0.22:
                return True, f"检索证据与问题核心词重合度过低（{overlap_ratio:.2f}），不足以支撑可靠回答。"

    return False, None


def validate_and_repair_citations(
    citations: list[str],
    retrieved: list[RetrievedChunk],
) -> dict[str, Any]:
    """核验模型输出的每个 Citation 是否真实存在于召回集合中；非法引用触发自动清洗与纠错。"""
    valid_pool = [r.chunk.chunk_id for r in retrieved]
    valid_set = set(valid_pool)

    kept: list[str] = []
    invalid: list[str] = []
    for cid in citations:
        if cid in valid_set:
            if cid not in kept:
                kept.append(cid)
        else:
            invalid.append(cid)

    repaired = False
    if invalid:
        repaired = True
        if not kept and valid_pool:
            # 纠错回退：绑定至排名第一的真实高分证据块
            kept = [valid_pool[0]]

    return {
        "citations": kept,
        "invalid_citations": invalid,
        "repaired": repaired,
        "valid": len(invalid) == 0 and (len(kept) > 0 or len(valid_pool) == 0),
    }
