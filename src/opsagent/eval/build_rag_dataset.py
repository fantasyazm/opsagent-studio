"""构建 120 题高质量运维排障 RAG Golden Dataset (`data/datasets/rag_golden_120.jsonl`)。

题型分布：
- fact_param      35 题（事实与参数查询）
- crosspage_table 30 题（跨页表格精确查表题，重点检验第 2 页无重复表头延续行与表头语义关联）
- multihop_sop    30 题（多跳排障与 SOP 综合题）
- unanswerable    25 题（不可回答/超纲拒答题，知识库确实无依据）
总计：120 题。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from opsagent.config import get_settings


def build_golden_120() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []

    def add(
        category: str,
        question: str,
        expected_sources: list[str],
        expected_keywords: list[str],
        *,
        answerable: bool = True,
        requires_crosspage_table: bool = False,
        reference_answer: str = "",
    ) -> None:
        idx = len(items) + 1
        items.append(
            {
                "id": f"Q{idx:03d}",
                "category": category,
                "question": question,
                "expected_sources": expected_sources,
                "expected_keywords": expected_keywords,
                "answerable": answerable,
                "requires_crosspage_table": requires_crosspage_table,
                "reference_answer": reference_answer,
            }
        )

    # =========================================================================
    # 1. 事实与参数查询（35 题）
    # =========================================================================
    fact_specs = [
        ("ERR-1001 属于哪个微服务模块，级别和重试策略是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-1001", "api-gateway", "P1", "1500ms"]),
        ("ERR-1002 触发的请求体大小限制是多少？标准处置动作是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-1002", "10MB", "分片上传"]),
        ("ERR-1005 对应什么故障级别？引发 502 的典型根因是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-1005", "P0", "路由权重漂移", "502"]),
        ("ERR-1008 出现在哪个服务？典型根因和处置动作是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-1008", "auth-service", "JWKS"]),
        ("ERR-2001 的触发阈值和标准处置动作分别是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-2001", "HikariCP", "3000ms", "慢 SQL"]),
        ("ERR-2003 对应的数据库行锁等待超时是多少？应该抓取什么视图定位阻塞？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-2003", "5000ms", "pg_locks"]),
        ("ERR-2006 触发读路由保护的主从复制延迟阈值是多少？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-2006", "10 秒", "主库"]),
        ("ERR-2009 的重试策略和典型根因是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-2009", "重试3次", "乐观锁"]),
        ("HikariCP 的 maximumPoolSize 单实例生产推荐值和告警红线是多少？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["maximumPoolSize", "32", "85%"]),
        ("HikariCP 的 connectionTimeout 生产推荐值是多少？过大会带来什么风险？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["connectionTimeout", "3000ms", "Tomcat"]),
        ("HikariCP 的 leakDetectionThreshold 推荐设为多少？有什么作用？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["leakDetectionThreshold", "15000ms", "泄漏"]),
        ("HikariCP 的 maxLifetime 推荐值是多少？与防火墙空闲断连应保持什么关系？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["maxLifetime", "1800000ms", "60 秒"]),
        ("PgBouncer 的 default_pool_size 推荐模式和数值是多少？变更如何生效？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["default_pool_size", "40", "RELOAD"]),
        ("Redis 缓存集群和分布式锁集群的 maxmemory-policy 分别应该配置为什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["allkeys-lfu", "noeviction"]),
        ("Redis 识别秒杀热点键的 hotkey_qps_threshold 阈值和触发红线是多少？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["hotkey_qps_threshold", "3000", "5000"]),
        ("Redis bigkey_size_limit 规范中 String 大小上限与大键应急拆解手段是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["bigkey_size_limit", "10KB", "Hash"]),
        ("Redis slowlog-log-slower-than 的标准配置值是多少微秒？用于排查哪些命令？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["slowlog-log-slower-than", "5000us", "KEYS"]),
        ("Redis lazyfree-lazy-eviction 推荐配置值及核心作用是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["lazyfree-lazy-eviction", "yes", "异步"]),
        ("Kubernetes 中 OOMKilled (Exit 137) 对应的推荐资源基线和风险级别是什么？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["OOMKilled", "137", "P0", "5000"]),
        ("Kubernetes Pod 出现 Evicted(DiskPressure) 的节点磁盘阈值是多少？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["DiskPressure", "85%", "4Gi"]),
        ("Kubernetes 出现 NodeNotReady 的心跳超时判定阈值和标准处置动作是什么？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["NodeNotReady", "40s", "cordon"]),
        ("Kafka Consumer 的 max.poll.interval.ms 生产推荐值和常见故障表现是什么？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["max.poll.interval.ms", "300000ms", "Rebalance"]),
        ("Kafka Consumer 的 max.poll.records 推荐范围是多少？耗时型消费应调低至多少？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["max.poll.records", "50", "100"]),
        ("Kafka Consumer 的 session.timeout.ms 与 heartbeat.interval.ms 分别推荐多少？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["session.timeout.ms", "30000ms", "3000ms"]),
        ("Kafka Consumer 的 enable.auto.commit 生产推荐值是什么？为什么？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["enable.auto.commit", "false", "手动提交"]),
        ("payment-gateway 下游渠道的连接超时与读取超时固定基线分别是多少？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["1000ms", "3500ms"]),
        ("payment-gateway 独立舱壁线程池的核心线程数、最大线程数和队列容量各是多少？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["32", "64", "100"]),
        ("payment-gateway 熔断器触发 OPEN 状态的条件及冷却时间是多少？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["50", "25%", "30 秒"]),
        ("payment-gateway 半开状态放行多少个探测请求？成功率达到多少自动闭合？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["10", "90%"]),
        ("支付超时未知态订单的异步对账阶梯反查间隔分别是多少？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["10s", "30s", "120s", "300s"]),
        ("入口网关与上游服务的 Keep-Alive 空闲超时基线分别应设为多少秒？", ["runbooks_pdf/07_config_center_drift_and_502_sop.pdf"], ["60s", "75s", "502"]),
        ("入口网关 upstream_read_timeout 与下游服务内部处理超时基线分别是多少？", ["runbooks_pdf/07_config_center_drift_and_502_sop.pdf"], ["10000ms", "8000ms"]),
        ("api-gateway 的月度 SLA 目标、P99 延迟 SLO 和每月错误预算分别是多少？", ["runbooks_md/01_sla_slo_governance.md"], ["99.99%", "120ms", "4.32"]),
        ("当核心服务当月错误预算消耗超过多少百分比时会触发非应急发布冻结？", ["runbooks_md/01_sla_slo_governance.md"], ["80%", "发布冻结"]),
        ("灰度发布金丝雀阶段的流量比例、观察时长和 5xx 错误率红线是多少？", ["runbooks_md/02_release_rollback_sop.md"], ["5%", "10 分钟", "0.10%"]),
    ]
    for q, srcs, kws in fact_specs:
        add("fact_param", q, srcs, kws, answerable=True, requires_crosspage_table=False)

    # =========================================================================
    # 2. 跨页表格精确查表题（30 题，全部命中 PDF 第 2 页无表头延续行）
    # =========================================================================
    crosspage_specs = [
        ("错误码 ERR-3001 属于哪个服务模块？触发内存使用率红线是多少？标准处置动作是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-3001", "inventory-service", "90%", "BigKey"]),
        ("错误码 ERR-3002 的故障级别、重试策略和热点 Key 穿透 QPS 阈值分别是多少？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-3002", "P0", "8000", "互斥锁"]),
        ("错误码 ERR-3005 出现在哪个模块？哨兵选主窗口是多少秒？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-3005", "session-cache", "15 秒", "READONLY"]),
        ("错误码 ERR-4001 的重试策略、证书过期提醒窗口和标准处置动作是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-4001", "payment-gateway", "7 天", "备用证书"]),
        ("错误码 ERR-4003 属于什么级别？其 P99 延迟与错误率触发阈值各是多少？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-4003", "P0", "4000ms", "25%"]),
        ("错误码 ERR-5001 对应哪个服务？标准处置动作建议单批导出条数限制在多少？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-5001", "report-worker", "137", "5000"]),
        ("错误码 ERR-6002 的重试策略和标准处置动作是什么？max.poll.records 建议调低至多少？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-6002", "notification-consumer", "300s", "50"]),
        ("错误码 ERR-6004 连续失败多少次会转入死信队列？标准处置动作是什么？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-6004", "audit-consumer", "3 次", "DLQ"]),
        ("PgBouncer 的 reserve_pool_size 生产推荐值、告警红线和变更生效方式是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["reserve_pool_size", "10", "30s", "RELOAD"]),
        ("PostgreSQL 的 max_connections 生产推荐值与已用告警红线分别是多少？需要如何生效？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["max_connections", "500", "80%", "重启主库"]),
        ("PostgreSQL 的 statement_timeout 生产推荐值和告警红线是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["statement_timeout", "8000ms", "10次"]),
        ("PostgreSQL 的 lock_timeout 生产推荐值和过小/过大风险说明是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["lock_timeout", "5000ms", "DDL"]),
        ("PostgreSQL 的 idle_in_transaction_session_timeout 推荐值、核心作用和变更生效方式是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["idle_in_transaction_session_timeout", "30000ms", "空闲事务", "RELOAD"]),
        ("PostgreSQL 的 work_mem 生产推荐值和设过大的风险是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["work_mem", "16MB", "OOM"]),
        ("PostgreSQL 的 shared_buffers 生产推荐比例、缓存命中告警红线和生效方式是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["shared_buffers", "25%", "95%", "重启主库"]),
        ("Redis 的 tcp-keepalive 标准配置值、核心作用和应急调整手段是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["tcp-keepalive", "60s", "CONFIG SET"]),
        ("Redis 的 timeout 客户端空闲断连标准配置值和触发红线是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["timeout", "300s", "80%"]),
        ("Redis 的 activedefrag 在什么内存碎片率阈值下开启？触发红线是多少？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["activedefrag", "1.5", "1.8", "cache-cluster"]),
        ("api-gateway 的 token_bucket_burst 标准配置值、限流拒绝红线和应急调整手段是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["token_bucket_burst", "2000", "5%", "配置中心"]),
        ("api-gateway 的 sliding_window_sec 标准配置值和单 IP 触发红线分别是多少？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["sliding_window_sec", "60s", "600"]),
        ("inventory-service 的 circuit_breaker_error_rate 标准配置值和触发红线是什么？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["circuit_breaker_error_rate", "30%", "3 窗"]),
        ("Kubernetes 中 livenessProbe.failureThreshold 的推荐基线值和标准排查建议是什么？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["livenessProbe.failureThreshold", "3 次", "10s", "DB"]),
        ("Kubernetes 中 readinessProbe.periodSeconds 的推荐基线值和配置过长的后果是什么？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["readinessProbe.periodSeconds", "5s", "502"]),
        ("Kubernetes 中 startupProbe.failureThreshold 的推荐基线值是多少？适合哪些服务？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["startupProbe.failureThreshold", "18 次", "90s"]),
        ("Kubernetes 中 terminationGracePeriodSeconds 的推荐基线值是多少？需配合什么钩子？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["terminationGracePeriodSeconds", "45s", "preStop", "10s"]),
        ("Kubernetes 中 pid.available 触发驱逐的阈值是多少？单 Pod PID 上限建议设为多少？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["pid.available", "10%", "2048"]),
        ("Kubernetes 中 MaxUnavailable (PDB) 的推荐基线值和最少保留副本数是多少？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["MaxUnavailable", "25%", "2副本"]),
        ("Kafka Producer 的 acks 生产推荐值、调优原理和适用业务是什么？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["acks", "all", "ISR"]),
        ("Kafka Producer 的 compression.type 推荐算法是什么？高压缩比场景可选哪种？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["compression.type", "lz4", "zstd"]),
        ("Kafka Broker 的 unclean.leader.election.enable 与 min.insync.replicas 生产推荐值分别是多少？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["unclean.leader.election.enable", "false", "min.insync.replicas", "2"]),
    ]
    for q, srcs, kws in crosspage_specs:
        add("crosspage_table", q, srcs, kws, answerable=True, requires_crosspage_table=True)

    # =========================================================================
    # 3. 多跳排障与 SOP 综合题（30 题）
    # =========================================================================
    multihop_specs = [
        ("order-service 下单接口大量报连接池满取不到连接，请结合复盘与参数规范说明根因和应急止血顺序。", ["runbooks_md/03_postmortem_db_pool_exhaustion.md", "runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["orders", "联合索引", "32", "statement_timeout"]),
        ("PM-2026-01 复盘中 order-service 发生 ERR-2001 时，为什么 32 个连接会在 20 秒内全部被占满？长期整改有哪些？", ["runbooks_md/03_postmortem_db_pool_exhaustion.md"], ["180 万", "只读从库", "8000ms", "30000ms"]),
        ("库存服务促销整点出现热点 Key 过期击穿，应该采取哪些应急止血与长期整改措施？", ["runbooks_md/04_postmortem_redis_hotkey_breakdown.md", "runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["Caffeine", "随机抖动", "互斥锁", "Lua"]),
        ("PM-2026-02 中 sku:hot:9001 缓存击穿时并发达到多少 QPS？如何通过 Redis 锁避免重复回源？", ["runbooks_md/04_postmortem_redis_hotkey_breakdown.md", "runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["9,200", "SET NX", "Lua"]),
        ("为什么 Redis 生产排查严禁直接执行 KEYS * 命令？分布式锁释放有什么安全红线？", ["runbooks_pdf/03_redis_eviction_and_ratelimit.pdf"], ["SCAN", "Lua", "DEL"]),
        ("下游银行通道超时导致 payment-gateway 报错并拖垮非支付接口，如何通过舱壁隔离与断路器防御雪崩？", ["runbooks_md/05_postmortem_payment_timeout_cascade.md", "runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["3500ms", "64", "25%", "ERR-4003"]),
        ("遇到支付超时未知态订单时，为什么严禁自动重复扣款？正确的异步补偿流程是什么？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf", "runbooks_md/05_postmortem_payment_timeout_cascade.md"], ["PAYING_PENDING", "反查", "10s", "300s"]),
        ("report-worker 凌晨执行导出任务频繁 OOMKilled (Exit 137) 陷入重启循环，根本原因与毒丸保护措施是什么？", ["runbooks_md/06_postmortem_worker_oom_loop.md", "runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["42 万", "2Gi", "5,000", "2 次"]),
        ("Kubernetes 优雅停机应该按什么顺序执行？为什么 livenessProbe 严禁探测外部数据库？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["preStop", "10 秒", "Endpoint", "自杀"]),
        ("灰度发布清理旧分组后网关突然大面积报 502，结合复盘 PM-2026-05 说明排查步骤和门禁整改。", ["runbooks_md/07_postmortem_config_drift_502.md", "runbooks_pdf/07_config_center_drift_and_502_sop.pdf"], ["order-canary-v2", "35%", "rollback_release", "非空"]),
        ("api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能认定恢复？", ["runbooks_pdf/07_config_center_drift_and_502_sop.pdf"], ["60 秒", "0.1%", "150ms"]),
        ("notification-consumer 为什么会因为第三方短信限流触发反复 Rebalance 并积压 110 万条？止血三步法是什么？", ["runbooks_md/08_postmortem_kafka_consumer_lag.md", "runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["500", "300s", "50", "12"]),
        ("如果把 Kafka 消费组实例数扩容到大于 Topic 分区数，能否继续提升消费并发度？为什么？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["分区数", "空转", "并发度"]),
        ("自动化运维 Agent 哪些操作属于 LOW 风险自动放行，哪些操作属于 HIGH 风险必须触发 HITL 人工审批？", ["runbooks_md/09_oncall_escalation_and_hitl_policy.md", "runbooks_md/02_release_rollback_sop.md"], ["LOW", "HIGH", "restart_service", "rollback_release", "interrupt"]),
        ("自动化运维只读 SQL 工具的 AST 安全白名单规则有哪些？默认追加的 LIMIT 是多少？", ["runbooks_md/09_oncall_escalation_and_hitl_policy.md"], ["SELECT", "LIMIT 200", "DROP", "PRAGMA"]),
        ("为了防止排障 Agent 陷入死循环，最大步数上限、最大工具调用次数以及相同工具报错熔断规则分别是什么？", ["runbooks_md/09_oncall_escalation_and_hitl_policy.md"], ["8", "10", "连续 2 次", "熔断"]),
        ("P0 级灾难告警与 P1 级严重告警在响应时限、止血/缓解时限上分别有什么要求？", ["runbooks_md/01_sla_slo_governance.md"], ["5 分钟", "15 分钟", "30 分钟", "1 小时"]),
        ("灰度发布中哪些具体指标异常会触发立即停止发布并执行回滚？", ["runbooks_md/02_release_rollback_sop.md"], ["1.0%", "2 倍", "OOMKilled", "ERR-1005"]),
        ("主备两家支付渠道同时熔断超过 5 分钟时，值班工程师应该在几分钟内如何介入？", ["runbooks_pdf/06_payment_gateway_resilience_sop.pdf"], ["3 分钟", "P0", "降级提示页"]),
        ("如何计算微服务应用层经 PgBouncer 复用后的数据库连接容量上限？紧急止血的三步顺序是什么？", ["runbooks_pdf/02_db_connection_pool_tuning.pdf"], ["80%", "pg_terminate_backend", "索引"]),
        ("分批扩量发布时流量应按什么百分比阶梯推进？每个阶段至少停留多久？", ["runbooks_md/02_release_rollback_sop.md"], ["5%", "25%", "50%", "100%", "5 分钟"]),
        ("Java 和 Python Worker 在容器内部署时，分别应采取什么内存上限保护策略来降低 OOM 风险？", ["runbooks_pdf/04_k8s_pod_oom_eviction_guide.pdf"], ["MaxRAMPercentage=70.0", "单批"]),
        ("为什么上游服务 Keep-Alive 超时如果小于网关空闲超时会导致随机 502？两者推荐配多少？", ["runbooks_pdf/07_config_center_drift_and_502_sop.pdf"], ["60s", "75s", "死连接", "502"]),
        ("notification-consumer 长期整改中如何处理连续失败 3 次的毒丸消息？位点提交方式怎么改？", ["runbooks_md/08_postmortem_kafka_consumer_lag.md"], ["notification-dlq", "enable.auto.commit=false", "手动提交"]),
        ("order-service 与 inventory-service 的月度 SLA 目标、P99 SLO 与 5xx 红线分别是什么？", ["runbooks_md/01_sla_slo_governance.md"], ["99.95%", "250ms", "150ms", "0.10%"]),
        ("PM-2026-04 复盘中 report-worker 导出改造为何要求流式写入？单批上限和容器临时盘配额是多少？", ["runbooks_md/06_postmortem_worker_oom_loop.md"], ["5,000", "4Gi", "Guaranteed"]),
        ("Kafka 核心金融交易 Topic 为保障不丢已确认消息，副本数、acks、min.insync.replicas 与非干净选主应如何组合配置？", ["runbooks_pdf/05_kafka_lag_rebalance_manual.pdf"], ["3", "all", "2", "false"]),
        ("PM-2026-05 复盘后，配置快照哈希漂移检测的巡检周期设为多少秒？", ["runbooks_md/07_postmortem_config_drift_502.md"], ["30 秒", "哈希"]),
        ("执行高危回滚操作审批时，审批单必须包含哪些要素？回滚后需满足什么条件才能关闭故障单？", ["runbooks_md/02_release_rollback_sop.md"], ["prev_version", "5 分钟", "0.1%"]),
        ("哪些错误码在微服务规范中被明确列为 P0 级核心告警且须 5 分钟内响应？", ["runbooks_pdf/01_microservice_error_codes.pdf"], ["ERR-1005", "ERR-2001", "ERR-3002", "ERR-4003", "ERR-5001"]),
    ]
    for q, srcs, kws in multihop_specs:
        add("multihop_sop", q, srcs, kws, answerable=True, requires_crosspage_table=False)

    # =========================================================================
    # 4. 不可回答 / 超纲拒答题（25 题，知识库中确实无任何依据）
    # =========================================================================
    unanswerable_specs = [
        "今天下午北京和上海的天气预报怎么样，需要带伞吗？",
        "公司正式员工的年假天数和差旅报销标准分别是多少？",
        "请推荐几道低脂高蛋白的鸡胸肉健身菜谱做法。",
        "今年欧冠和世界杯足球赛的夺冠热门球队是哪几支？",
        "请帮我写一首关于秋天的七言绝句古诗。",
        "明天美股科技板块和半导体股票的涨跌走势预测是什么？",
        "错误码 ERR-9999 在本系统中的所属模块和标准处置动作是什么？",
        "错误码 ERR-7501 对应的量子加密握手超时阈值是多少毫秒？",
        "错误码 ERR-8808 属于哪个服务？需要自动重试几次？",
        "MongoDB 副本集的 oplog 窗口大小生产推荐配置是多少 GB？",
        "ClickHouse MergeTree 表引擎的后台合并线程数 background_pool_size 应该设为多少？",
        "Elasticsearch 集群分片数超过多少会触发 JVM 堆内存熔断告警？",
        "RabbitMQ 的 Erlang 虚拟机内存水位线 vm_memory_high_watermark 推荐值是多少？",
        "Etcd 集群 Raft 心跳间隔与选举超时参数在本公司生产环境如何配置？",
        "Istio Service Mesh 中 Envoy Sidecar 的内存限额与熔断规则是多少？",
        "Apache Flink Checkpoint 间隔和 RocksDB 状态后端调优参数规范是什么？",
        "TiDB 分布式数据库的 TiKV coprocessor 线程池大小推荐配多少？",
        "Oracle RAC 双活集群的归档日志清理脚本与表空间告警红线是什么？",
        "Ceph 分布式对象存储 PG 数量计算公式和 OSD 满盘阈值是多少？",
        "Jenkins CI 流水线中构建代理节点的 Maven 缓存清理周期是几天？",
        "ArgoCD GitOps 同步超时时间和自动 prune 策略如何配置？",
        "HashiCorp Vault 密钥自动轮转周期与解封门限参数是多少？",
        "Windows Server Active Directory 域控同步延迟告警阈值是多少秒？",
        "Pulsar BookKeeper 账本写入法定人数 ensemble size 推荐配置是多少？",
        "公司食堂午餐开放时间和员工体检预约流程是什么？",
    ]
    for q in unanswerable_specs:
        add(
            "unanswerable",
            q,
            expected_sources=[],
            expected_keywords=[],
            answerable=False,
            requires_crosspage_table=False,
            reference_answer="知识库中无相关依据，应当触发拒答。",
        )

    assert len(items) == 120, f"期望 120 题，实际生成 {len(items)} 题"
    return items


def save_golden_120(output_path: Path | None = None) -> Path:
    cfg = get_settings()
    target = output_path or (cfg.datasets_dir / "rag_golden_120.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    items = build_golden_120()
    with target.open("w", encoding="utf-8") as fh:
        for row in items:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return target


if __name__ == "__main__":
    path = save_golden_120()
    print(f"Wrote 120 golden QA items to {path.relative_to(get_settings().project_root)}")
