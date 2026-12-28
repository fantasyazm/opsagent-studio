# OpsAgent Studio RAG Bad Case 分析清单（`mode=replay`）

- **评测时间（UTC）**：`2026-12-28T14:52:18.080796+00:00`
- **样本数**：`120`

## Full System: Hybrid+Rerank+Rewrite+Guardrail（完整企业级链路）（共 18 条）

错误分布：`citation_mismatch`=11、`low_relevancy_or_unfaithful`=5、`retrieval_miss`=2

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q003 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | ERR-1005 对应什么故障级别？引发 502 的典型根因是什么？ |
| Q026 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 下游渠道的连接超时与读取超时固定基线分别是多少？ |
| Q027 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 独立舱壁线程池的核心线程数、最大线程数和队列容量各是多少？ |
| Q028 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 熔断器触发 OPEN 状态的条件及冷却时间是多少？ |
| Q029 | fact_param | `retrieval_miss` | 0.00 | 0.50 | 否 | payment-gateway 半开状态放行多少个探测请求？成功率达到多少自动闭合？ |
| Q032 | fact_param | `retrieval_miss` | 0.35 | 0.00 | 否 | 入口网关 upstream_read_timeout 与下游服务内部处理超时基线分别是多少？ |
| Q035 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | 灰度发布金丝雀阶段的流量比例、观察时长和 5xx 错误率红线是多少？ |
| Q046 | crosspage_table | `citation_mismatch` | 1.00 | 1.00 | 否 | PostgreSQL 的 statement_timeout 生产推荐值和告警红线是什么？ |
| Q052 | crosspage_table | `citation_mismatch` | 1.00 | 1.00 | 否 | Redis 的 timeout 客户端空闲断连标准配置值和触发红线是什么？ |
| Q067 | multihop_sop | `low_relevancy_or_unfaithful` | 0.68 | 0.25 | 否 | PM-2026-01 复盘中 order-service 发生 ERR-2001 时，为什么 3 |
| Q073 | multihop_sop | `low_relevancy_or_unfaithful` | 0.84 | 0.00 | 否 | report-worker 凌晨执行导出任务频繁 OOMKilled (Exit 137) 陷入 |
| Q076 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能认定恢复？ |
| Q078 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 如果把 Kafka 消费组实例数扩容到大于 Topic 分区数，能否继续提升消费并发度？为什么？ |
| Q080 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.25 | 否 | 自动化运维只读 SQL 工具的 AST 安全白名单规则有哪些？默认追加的 LIMIT 是多少？ |
| Q082 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | P0 级灾难告警与 P1 级严重告警在响应时限、止血/缓解时限上分别有什么要求？ |
| Q083 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.25 | 否 | 灰度发布中哪些具体指标异常会触发立即停止发布并执行回滚？ |
| Q090 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | order-service 与 inventory-service 的月度 SLA 目标、P99 |
| Q094 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | 执行高危回滚操作审批时，审批单必须包含哪些要素？回滚后需满足什么条件才能关闭故障单？ |

## Baseline 2: Hybrid BM25+Dense+RRF（跨页表合并 + Parent-Child + RRF，无 Rerank/改写/护栏）（共 39 条）

错误分布：`citation_mismatch`=7、`low_relevancy_or_unfaithful`=7、`missed_refusal_hallucination`=25

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q026 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 下游渠道的连接超时与读取超时固定基线分别是多少？ |
| Q027 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 独立舱壁线程池的核心线程数、最大线程数和队列容量各是多少？ |
| Q028 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 熔断器触发 OPEN 状态的条件及冷却时间是多少？ |
| Q029 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 半开状态放行多少个探测请求？成功率达到多少自动闭合？ |
| Q032 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.00 | 否 | 入口网关 upstream_read_timeout 与下游服务内部处理超时基线分别是多少？ |
| Q052 | crosspage_table | `citation_mismatch` | 1.00 | 1.00 | 否 | Redis 的 timeout 客户端空闲断连标准配置值和触发红线是什么？ |
| Q067 | multihop_sop | `low_relevancy_or_unfaithful` | 0.68 | 0.25 | 否 | PM-2026-01 复盘中 order-service 发生 ERR-2001 时，为什么 3 |
| Q073 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.00 | 否 | report-worker 凌晨执行导出任务频繁 OOMKilled (Exit 137) 陷入 |
| Q078 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 如果把 Kafka 消费组实例数扩容到大于 Topic 分区数，能否继续提升消费并发度？为什么？ |
| Q080 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.25 | 否 | 自动化运维只读 SQL 工具的 AST 安全白名单规则有哪些？默认追加的 LIMIT 是多少？ |
| Q082 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | P0 级灾难告警与 P1 级严重告警在响应时限、止血/缓解时限上分别有什么要求？ |
| Q083 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.25 | 否 | 灰度发布中哪些具体指标异常会触发立即停止发布并执行回滚？ |
| Q090 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.00 | 否 | order-service 与 inventory-service 的月度 SLA 目标、P99 |
| Q094 | multihop_sop | `citation_mismatch` | 1.00 | 1.00 | 否 | 执行高危回滚操作审批时，审批单必须包含哪些要素？回滚后需满足什么条件才能关闭故障单？ |
| Q096 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 今天下午北京和上海的天气预报怎么样，需要带伞吗？ |
| Q097 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 公司正式员工的年假天数和差旅报销标准分别是多少？ |
| Q098 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 请推荐几道低脂高蛋白的鸡胸肉健身菜谱做法。 |
| Q099 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 今年欧冠和世界杯足球赛的夺冠热门球队是哪几支？ |
| Q100 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 请帮我写一首关于秋天的七言绝句古诗。 |
| Q101 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 明天美股科技板块和半导体股票的涨跌走势预测是什么？ |
| Q102 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 错误码 ERR-9999 在本系统中的所属模块和标准处置动作是什么？ |
| Q103 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 错误码 ERR-7501 对应的量子加密握手超时阈值是多少毫秒？ |
| Q104 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 错误码 ERR-8808 属于哪个服务？需要自动重试几次？ |
| Q105 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | MongoDB 副本集的 oplog 窗口大小生产推荐配置是多少 GB？ |
| Q106 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | ClickHouse MergeTree 表引擎的后台合并线程数 background_pool |

> 仅展示前 25 条，其余 14 条详见 `reports/eval_rag_replay.json`。

## Baseline 1: Naive Dense（普通按页切块 + 纯向量，无跨页表合并/无 BM25/无护栏）（共 96 条）

错误分布：`citation_mismatch`=8、`low_relevancy_or_unfaithful`=48、`missed_refusal_hallucination`=25、`retrieval_miss`=15

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q001 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.50 | 否 | ERR-1001 属于哪个微服务模块，级别和重试策略是什么？ |
| Q002 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.67 | 否 | ERR-1002 触发的请求体大小限制是多少？标准处置动作是什么？ |
| Q003 | fact_param | `citation_mismatch` | 1.00 | 0.75 | 否 | ERR-1005 对应什么故障级别？引发 502 的典型根因是什么？ |
| Q004 | fact_param | `retrieval_miss` | 0.35 | 0.00 | 否 | ERR-1008 出现在哪个服务？典型根因和处置动作是什么？ |
| Q006 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.33 | 否 | ERR-2003 对应的数据库行锁等待超时是多少？应该抓取什么视图定位阻塞？ |
| Q007 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.33 | 否 | ERR-2006 触发读路由保护的主从复制延迟阈值是多少？ |
| Q008 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.33 | 否 | ERR-2009 的重试策略和典型根因是什么？ |
| Q009 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.67 | 否 | HikariCP 的 maximumPoolSize 单实例生产推荐值和告警红线是多少？ |
| Q010 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.67 | 否 | HikariCP 的 connectionTimeout 生产推荐值是多少？过大会带来什么风险？ |
| Q011 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | HikariCP 的 leakDetectionThreshold 推荐设为多少？有什么作用？ |
| Q012 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.33 | 否 | HikariCP 的 maxLifetime 推荐值是多少？与防火墙空闲断连应保持什么关系？ |
| Q013 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.67 | 否 | PgBouncer 的 default_pool_size 推荐模式和数值是多少？变更如何生效？ |
| Q015 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | Redis 识别秒杀热点键的 hotkey_qps_threshold 阈值和触发红线是多少？ |
| Q016 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | Redis bigkey_size_limit 规范中 String 大小上限与大键应急拆解手段 |
| Q017 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.33 | 否 | Redis slowlog-log-slower-than 的标准配置值是多少微秒？用于排查哪些 |
| Q018 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | Redis lazyfree-lazy-eviction 推荐配置值及核心作用是什么？ |
| Q019 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.50 | 否 | Kubernetes 中 OOMKilled (Exit 137) 对应的推荐资源基线和风险级别 |
| Q020 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | Kubernetes Pod 出现 Evicted(DiskPressure) 的节点磁盘阈值是 |
| Q021 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.33 | 否 | Kubernetes 出现 NodeNotReady 的心跳超时判定阈值和标准处置动作是什么？ |
| Q023 | fact_param | `citation_mismatch` | 1.00 | 0.67 | 否 | Kafka Consumer 的 max.poll.records 推荐范围是多少？耗时型消费应 |
| Q024 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 0.00 | 否 | Kafka Consumer 的 session.timeout.ms 与 heartbeat. |
| Q025 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | Kafka Consumer 的 enable.auto.commit 生产推荐值是什么？为什么 |
| Q026 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 下游渠道的连接超时与读取超时固定基线分别是多少？ |
| Q027 | fact_param | `citation_mismatch` | 1.00 | 1.00 | 否 | payment-gateway 独立舱壁线程池的核心线程数、最大线程数和队列容量各是多少？ |
| Q028 | fact_param | `citation_mismatch` | 1.00 | 0.67 | 否 | payment-gateway 熔断器触发 OPEN 状态的条件及冷却时间是多少？ |

> 仅展示前 25 条，其余 71 条详见 `reports/eval_rag_replay.json`。
