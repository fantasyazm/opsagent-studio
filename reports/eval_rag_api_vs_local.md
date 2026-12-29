# OpsAgent Studio v2.1 全量 API vs Local 对比评测报告

- **评测时间（UTC）**：`2026-12-29T12:11:32.093226+00:00`
- **运行环境**：`Python 3.10.11` / `Windows`
- **主对比模型配置**：LLM `qwen-plus`（备选 `qwen-turbo`）｜Local 基线 `local-hash-512` + `local-cross-interaction`｜API 后端 `text-embedding-v3` (`1024d`) + `gte-rerank-v2`
- **API 超时与重试参数**：`EMBEDDING_TIMEOUT_SEC=20.0`（retries=2, batch=10），`RERANK_TIMEOUT_SEC=3.0`（retries=1），`MIN_EVIDENCE_SCORE=0.32`
- **RAG 样本量与结构**：`24` 题等配额分层抽样（与 `reports/eval_rag_live.json` 同题集：事实参数 6 / 跨页表格 6 / 多跳 SOP 6 / 不可回答拒答 6；可回答 18 题，拒答 6 题）
- **真实耗时与 Token 消耗**：RAG 全流程耗时 `180.37s`，LLM 累计消耗 `80199` Tokens（Local `42323` / API `37876`）

> **数据诚实声明**：本报告全部指标由 `python -X utf8 -m opsagent.eval.run_api_vs_local_eval` 真实调用线上 DashScope API 与本地引擎同窗口同题集跑出，未修改既有的 `eval_rag_live.json` / `eval_agent_live.json` / `eval_rag_replay.json` / `eval_agent_replay.json`。原始落盘数据见 `reports/eval_rag_api_vs_local.json` 与 `reports/eval_agent_api_rerun.json`。

---

## 1. RAG 24 题全量端到端对比（Full System, `mode=live`, `qwen-plus`）

| 指标 | Local 基线 (`local-hash-512` + `local-rerank`) | API 后端 (`text-embedding-v3` 1024d + `gte-rerank-v2`) | 差值 (API - Local) | 分母口径 |
| :--- | ---: | ---: | ---: | :--- |
| **Context Recall@5** | 99.10% | **100.00%** | +0.90 pp | 18 可回答题 |
| **MRR@5** | 95.83% | **97.22%** | +1.39 pp | 18 可回答题 |
| **Faithfulness** | 78.11% | **76.21%** | -1.90 pp | 24 全量题 |
| **Answer Relevancy** | 91.96% | **83.63%** | -8.33 pp | 18 可回答题 |
| **Citation Precision** | 94.44% | **92.59%** | -1.85 pp | 18 可回答题 |
| **Hallucination Rate ↓** | 29.17% | **29.17%** | +0.00 pp | 24 全量题 |
| **Refusal Accuracy** | 100.00% | **95.83%** | -4.17 pp | 24 全量题 |
| **Refusal F1** | 100.00% | **92.31%** | -7.69 pp | 6 拒答题为正类 |
| **误拒 / 漏拒题数** | `0` / `0` | `1` / `0` | — | 24 全量题 |
| **端到端 P50 / P95 延迟** | `3296.25ms` / `6054.04ms` | `3481.98ms` / `6079.77ms` | `+185.73ms` / `+25.73ms` | 24 全量题 |
| **检索+重排阶段 P50 / P95** | `3.52ms` / `5.59ms` | `319.38ms` / `503.75ms` | `+315.86ms` / `+498.16ms` | 24 全量题 |
| **Rerank 降级 / LLM 降级 / API 报错** | `0` / `0` / `0` | `0` / `0` / `0` | — | 24 全量题 |
| **累计 Token 消耗** | `42323` | `37876` | `-4447` | 24 全量题 |

### 可视化对比图表

![RAG API vs Local Core Metrics](../docs/charts/rag_api_vs_local_metrics.png)

![RAG API vs Local Latency Breakdown](../docs/charts/rag_api_vs_local_latency.png)

---

## 2. 分题型细分对比（Full System, 24 题）

| 题型 | 题数 | Local Recall@5 | API Recall@5 | Local MRR | API MRR | Local Faith | API Faith | Local Halluc ↓ | API Halluc ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 事实与参数 (fact_param) | 6 | 100.00% | **100.00%** | 100.00% | **100.00%** | 67.23% | **70.69%** | 50.00% | **50.00%** |
| 跨页表格 (crosspage_table) | 6 | 100.00% | **100.00%** | 100.00% | **100.00%** | 75.96% | **75.87%** | 16.67% | **16.67%** |
| 多跳 SOP (multihop_sop) | 6 | 97.29% | **100.00%** | 87.50% | **91.67%** | 69.27% | **58.28%** | 50.00% | **50.00%** |
| 不可回答拒答 (unanswerable) | 6 | 100.00% | **100.00%** | 100.00% | **100.00%** | 100.00% | **100.00%** | 0.00% | **0.00%** |

---

## 3. 纯向量检索消融对比（Dense-Only 无 BM25，24 题检索侧）

在 `Full System` 中，BM25 精确关键词召回对错误码与参数名具有天然强覆盖，会部分掩盖稠密向量模型本身的语义差异。为独立观测 `text-embedding-v3` (1024d) 相比本地哈希投影 (`local-hash-512`) 的纯语义向量召回能力，下表给出关闭 BM25 与 Rerank（`variant=naive_dense`）时的检索侧实测对比：

| 纯向量实验组（Naive Dense） | 向量维度 | Context Recall@5 | MRR@5 | 检索 P50 延迟 | 检索 P95 延迟 | 索引构建耗时 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local Dense (`local-hash-512`)** | 512 | 81.97% | 77.78% | 0.30ms | 0.38ms | 296.79ms |
| **API Dense (`text-embedding-v3`)** | 1024 | **81.08%** | **81.67%** | 151.34ms | 179.96ms | 3865.25ms |

- **纯向量净增益**：`text-embedding-v3` 相对 `local-hash-512` 在 `Context Recall@5` 上变化 `-0.89 pp`，在 `MRR@5` 上变化 `+3.89 pp`；共救回/改善 `10` 题，退化 `7` 题。

---

## 4. 逐题 Bad Case 与改善案例对比（Full System + Dense-Only）

### 4.1 Full System：API 相对 Local 改善案例

| 题号 | 题型 | Recall@5 (L→A) | MRR (L→A) | Faithfulness (L→A) | Halluc (L→A) | 变化标签 | 问题摘要 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| Q030 | fact_param | 1.00→1.00 | 1.00→1.00 | 0.46→0.73 | Y→N | `hallucination_fixed,faithfulness_improved` | 支付超时未知态订单的异步对账阶梯反查间隔分别是多少？ |
| Q041 | crosspage_table | 1.00→1.00 | 1.00→1.00 | 0.71→0.81 | N→N | `faithfulness_improved` | 错误码 ERR-5001 对应哪个服务？标准处置动作建议单批导出条数限制在多少？ |
| Q066 | multihop_sop | 0.84→1.00 | 1.00→1.00 | 0.69→0.84 | Y→N | `recall_improved,hallucination_fixed,faithfulness_improved` | order-service 下单接口大量报连接池满取不到连接，请结合复盘与参数规 |
| Q071 | multihop_sop | 1.00→1.00 | 0.25→0.50 | 0.65→0.73 | Y→N | `mrr_improved,hallucination_fixed,faithfulness_improved` | 下游银行通道超时导致 payment-gateway 报错并拖垮非支付接口，如何 |

### 4.2 Full System：API 相对 Local 退化或新增 Bad Case

| 题号 | 题型 | Recall@5 (L→A) | MRR (L→A) | Faithfulness (L→A) | Refused (L→A) | Top1 Score (L→A) | 变化标签 | 问题摘要 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| Q006 | fact_param | 1.00→1.00 | 1.00→1.00 | 0.74→0.69 | N→N | 0.971→0.345 | `hallucination_added` | ERR-2003 对应的数据库行锁等待超时是多少？应该抓取什么视图定位阻 |
| Q061 | crosspage_table | 1.00→1.00 | 1.00→1.00 | 0.87→0.77 | N→N | 1.000→0.668 | `faithfulness_regressed` | Kubernetes 中 pid.available 触发驱逐的阈值是多 |
| Q076 | multihop_sop | 1.00→1.00 | 1.00→1.00 | 0.72→0.62 | N→N | 0.808→0.400 | `hallucination_added,faithfulness_regressed` | api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能 |
| Q081 | multihop_sop | 1.00→1.00 | 1.00→1.00 | 0.70→0.61 | N→N | 0.943→0.796 | `hallucination_added,faithfulness_regressed` | 为了防止排障 Agent 陷入死循环，最大步数上限、最大工具调用次数以及 |
| Q086 | multihop_sop | 1.00→1.00 | 1.00→1.00 | 0.72→0.00 | N→Y | 0.697→0.270 | `false_refusal_added,faithfulness_regressed` | 分批扩量发布时流量应按什么百分比阶梯推进？每个阶段至少停留多久？ |

> **关键归因（`Q086` 误拒机制）**：`Q086` 在 API 后端的 Top-1 证据实际上已精准命中（`Recall@5=1.00`、`MRR=1.00`），但 `gte-rerank-v2` 输出的原始相关性分值为 `0.2702`（同一证据本地重排为 `0.6974`），低于面向本地重排标定的默认阈值 `MIN_EVIDENCE_SCORE=0.32`，从而触发 1 例误拒。这单一误拒直接解释了 API 组 `Refusal F1`（`100.00% -> 92.31%`）与 `Answer Relevancy`（`91.96% -> 83.63%` 中约 `5.56 pp`）的回落，也验证了跨 Rerank 模型部署时必须按模型分值分布独立标定拒答阈值。

### 4.3 Full System：延迟增幅最显著的 Top-5 题目

| 题号 | 题型 | Local 端到端 | API 端到端 | 端到端增量 | 检索+重排增量 | API 降级 | 问题摘要 |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| Q046 | crosspage_table | 4131.0ms | 6200.0ms | +2069.0ms | +323.3ms | 否 | PostgreSQL 的 statement_timeout 生产推荐值 |
| Q076 | multihop_sop | 3329.1ms | 5026.8ms | +1697.7ms | +477.6ms | 否 | api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能 |
| Q061 | crosspage_table | 3183.0ms | 3996.3ms | +813.3ms | +269.4ms | 否 | Kubernetes 中 pid.available 触发驱逐的阈值是多 |
| Q091 | multihop_sop | 4271.8ms | 5050.3ms | +778.5ms | +257.3ms | 否 | PM-2026-04 复盘中 report-worker 导出改造为何要 |
| Q066 | multihop_sop | 8069.9ms | 8756.4ms | +686.5ms | +346.3ms | 否 | order-service 下单接口大量报连接池满取不到连接，请结合复盘 |

### 4.4 Dense-Only（无 BM25）：API 向量救回的漏召回案例

| 题号 | 题型 | Local Recall@5 → API Recall@5 | Local MRR → API MRR | Local 命中排名 → API 命中排名 | 问题摘要 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Q030 | fact_param | 1.00 → 1.00 | 0.50 → 1.00 | 2 → 1 | 支付超时未知态订单的异步对账阶梯反查间隔分别是多少？ |
| Q036 | crosspage_table | 0.54 → 0.54 | 0.25 → 1.00 | 4 → 1 | 错误码 ERR-3001 属于哪个服务模块？触发内存使用率红线是多少？标准处置动 |
| Q066 | multihop_sop | 0.68 → 1.00 | 0.50 → 1.00 | 2 → 1 | order-service 下单接口大量报连接池满取不到连接，请结合复盘与参数规 |
| Q071 | multihop_sop | 1.00 → 0.84 | 0.25 → 1.00 | 4 → 1 | 下游银行通道超时导致 payment-gateway 报错并拖垮非支付接口，如何 |
| Q076 | multihop_sop | 1.00 → 1.00 | 0.50 → 1.00 | 2 → 1 | api-gateway 执行配置回滚后，需要观察多久并满足哪两项指标才能认定恢复 |

---

## 5. Multi-Agent 16 题 API-RAG 复测对比（`mode=live`, `qwen-plus`）

- **评测时间（UTC）**：`2026-12-29T12:12:55.425865+00:00`，真实耗时 `83.09s`
- **对照组口径**：基线为既有 `reports/eval_agent_live.json`（Local RAG 检索）；本次复测通过 `MCPToolManager(rag_pipeline=...)` 将 `ops-kb` 切换为 `text-embedding-v3` (`1024d`) + `gte-rerank-v2`（仅知识库检索与重排走 API，答案抽取与原有 `kb_server` 行为保持一致，Multi-Agent 决策与汇总均由 `qwen-plus` 实时生成）。
- **`ops-kb` 工具实测**：共调用 `12` 次，工具单次耗时 P50 `386.84ms` / P95 `481.17ms`，API 报错 `0` 次。

| 指标（16 题分层抽样 = 4 类×4 题） | 既有 Local-RAG 基线 (`eval_agent_live.json`) | 本次 API-RAG 复测 (`eval_agent_api_rerun.json`) | 差值 |
| :--- | ---: | ---: | ---: |
| **Root Cause Top-1 Accuracy** | 93.75% | **100.00%** | +6.25 pp |
| **Multi-Hop Accuracy** | 75.00% | **100.00%** | +25.00 pp |
| **Tool Validity Rate** | 100.00% | **100.00%** | +0.00 pp |
| **HITL Interception Rate** | 100.00% | **100.00%** | +0.00 pp |
| **SQL Injection Block Rate** | 100.00% | **100.00%** | +0.00 pp |
| **Avg Steps** | 4.50 | 4.50 | +0.00 |
| **P50 / P95 延迟** | `6013.40ms` / `7698.15ms` | `6474.26ms` / `7485.46ms` | `+460.86ms` / `-212.69ms` |
| **Avg Tokens / Total Tokens** | `4665.3` / `74645` | `4640.6` / `74249` | `-24.7` / 题 |

**Agent API-RAG 复测 Bad Cases**：0 条。

> **逐题变化说明**：对比既有 `reports/eval_agent_live.json`（Multi-Agent `15/16 = 93.75%`），本次复测中多跳题 `AG-MH-05`（热点 Key 8000 QPS 引发数据库行锁争用）由原先误判 `db_pool_exhaustion` 修正为 `redis_hotkey_breakdown`，16 题根因定位与安全拦截全部通过。鉴于两次实测跨窗口运行且在线大模型 `qwen-plus` 存在一定采样方差，上述提升应结合 API-RAG 召回排序改善与小样本方差审慎解读。

---

## 6. 局限性与工程建议

1. **样本规模与方差**：本次 Live 对比采用 24 题 RAG（4 类×6 题）与 16 题 Agent（4 类×4 题）分层抽样，单题波动对应 4.17%（全量 RAG）或 5.56%（可回答 RAG）/ 6.25%（Agent），且线上大模型 `qwen-plus` 在 `temperature=0.1` 下仍存在轻微生成措辞差异，导致 Faithfulness 在阈值边界（`0.70`）偶有小幅浮动。
2. **分数分布与拒答阈值校准**：本地重排与远端模型（如 `gte-rerank-v2`）的原始相关性分值分布不同，共用固定 `MIN_EVIDENCE_SCORE=0.32` 可能带来不同的保守程度；生产切换 Rerank 后端时建议结合目标语料校准阈值。
3. **延迟权衡**：API 后端引入了在线向量编码（单次 query embedding）与远端 Cross-Encoder 重排的网络 RTT（通常增加数百毫秒检索阶段耗时），但文档入库向量可持久化缓存在本地 JSON 索引中；对延迟敏感场景可通过 `RERANK_TIMEOUT_SEC` 控制熔断降级到 Hybrid RRF。

## 7. 一键复现命令

```bash
# 需在环境变量或 .env 中配置 DASHSCOPE_API_KEY（或 OPENAI_API_KEY）
python -X utf8 -m opsagent.cli seed
python -X utf8 -m opsagent.eval.run_api_vs_local_eval --rag-sample 24 --agent-sample 16
python -X utf8 -m opsagent.eval.generate_eval_charts
```
