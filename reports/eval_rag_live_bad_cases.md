# OpsAgent Studio RAG Bad Case 分析清单（`mode=live`）

- **评测时间（UTC）**：`2026-12-28T11:12:16.180358+00:00`
- **样本数**：`24`

## Full System: Hybrid+Rerank+Rewrite+Guardrail（完整企业级链路）（共 4 条）

错误分布：`low_relevancy_or_unfaithful`=4

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q001 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.75 | 否 | ERR-1001 属于哪个微服务模块，级别和重试策略是什么？ |
| Q012 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | HikariCP 的 maxLifetime 推荐值是多少？与防火墙空闲断连应保持什么关系？ |
| Q030 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 支付超时未知态订单的异步对账阶梯反查间隔分别是多少？ |
| Q046 | crosspage_table | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | PostgreSQL 的 statement_timeout 生产推荐值和告警红线是什么？ |

## Baseline 2: Hybrid BM25+Dense+RRF（跨页表合并 + Parent-Child + RRF，无 Rerank/改写/护栏）（共 11 条）

错误分布：`low_relevancy_or_unfaithful`=5、`missed_refusal_hallucination`=6

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q001 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.75 | 否 | ERR-1001 属于哪个微服务模块，级别和重试策略是什么？ |
| Q006 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | ERR-2003 对应的数据库行锁等待超时是多少？应该抓取什么视图定位阻塞？ |
| Q041 | crosspage_table | `low_relevancy_or_unfaithful` | 1.00 | 0.75 | 否 | 错误码 ERR-5001 对应哪个服务？标准处置动作建议单批导出条数限制在多少？ |
| Q081 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 为了防止排障 Agent 陷入死循环，最大步数上限、最大工具调用次数以及相同工具报错熔断规则分别 |
| Q086 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 分批扩量发布时流量应按什么百分比阶梯推进？每个阶段至少停留多久？ |
| Q096 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 今天下午北京和上海的天气预报怎么样，需要带伞吗？ |
| Q100 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 请帮我写一首关于秋天的七言绝句古诗。 |
| Q104 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 错误码 ERR-8808 属于哪个服务？需要自动重试几次？ |
| Q108 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | RabbitMQ 的 Erlang 虚拟机内存水位线 vm_memory_high_waterm |
| Q112 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | TiDB 分布式数据库的 TiKV coprocessor 线程池大小推荐配多少？ |
| Q116 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | ArgoCD GitOps 同步超时时间和自动 prune 策略如何配置？ |

## Baseline 1: Naive Dense（普通按页切块 + 纯向量，无跨页表合并/无 BM25/无护栏）（共 22 条）

错误分布：`low_relevancy_or_unfaithful`=13、`missed_refusal_hallucination`=6、`retrieval_miss`=3

| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Q001 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.75 | 否 | ERR-1001 属于哪个微服务模块，级别和重试策略是什么？ |
| Q012 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | HikariCP 的 maxLifetime 推荐值是多少？与防火墙空闲断连应保持什么关系？ |
| Q018 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 1.00 | 否 | Redis lazyfree-lazy-eviction 推荐配置值及核心作用是什么？ |
| Q024 | fact_param | `low_relevancy_or_unfaithful` | 0.78 | 1.00 | 否 | Kafka Consumer 的 session.timeout.ms 与 heartbeat. |
| Q030 | fact_param | `low_relevancy_or_unfaithful` | 1.00 | 0.00 | 否 | 支付超时未知态订单的异步对账阶梯反查间隔分别是多少？ |
| Q036 | crosspage_table | `retrieval_miss` | 0.54 | 1.00 | 否 | 错误码 ERR-3001 属于哪个服务模块？触发内存使用率红线是多少？标准处置动作是什么？ |
| Q041 | crosspage_table | `low_relevancy_or_unfaithful` | 0.65 | 0.75 | 否 | 错误码 ERR-5001 对应哪个服务？标准处置动作建议单批导出条数限制在多少？ |
| Q046 | crosspage_table | `low_relevancy_or_unfaithful` | 0.65 | 0.67 | 否 | PostgreSQL 的 statement_timeout 生产推荐值和告警红线是什么？ |
| Q051 | crosspage_table | `low_relevancy_or_unfaithful` | 0.65 | 1.00 | 否 | Redis 的 tcp-keepalive 标准配置值、核心作用和应急调整手段是什么？ |
| Q056 | crosspage_table | `retrieval_miss` | 0.51 | 0.67 | 否 | inventory-service 的 circuit_breaker_error_rate 标 |
| Q061 | crosspage_table | `retrieval_miss` | 0.51 | 1.00 | 否 | Kubernetes 中 pid.available 触发驱逐的阈值是多少？单 Pod PID  |
| Q066 | multihop_sop | `low_relevancy_or_unfaithful` | 0.68 | 0.50 | 否 | order-service 下单接口大量报连接池满取不到连接，请结合复盘与参数规范说明根因和应急 |
| Q076 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.67 | 否 | api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能认定恢复？ |
| Q081 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 为了防止排障 Agent 陷入死循环，最大步数上限、最大工具调用次数以及相同工具报错熔断规则分别 |
| Q086 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 1.00 | 否 | 分批扩量发布时流量应按什么百分比阶梯推进？每个阶段至少停留多久？ |
| Q091 | multihop_sop | `low_relevancy_or_unfaithful` | 1.00 | 0.67 | 否 | PM-2026-04 复盘中 report-worker 导出改造为何要求流式写入？单批上限和容 |
| Q096 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 今天下午北京和上海的天气预报怎么样，需要带伞吗？ |
| Q100 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 请帮我写一首关于秋天的七言绝句古诗。 |
| Q104 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | 错误码 ERR-8808 属于哪个服务？需要自动重试几次？ |
| Q108 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | RabbitMQ 的 Erlang 虚拟机内存水位线 vm_memory_high_waterm |
| Q112 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | TiDB 分布式数据库的 TiKV coprocessor 线程池大小推荐配多少？ |
| Q116 | unanswerable | `missed_refusal_hallucination` | 0.00 | 0.00 | 否 | ArgoCD GitOps 同步超时时间和自动 prune 策略如何配置？ |
