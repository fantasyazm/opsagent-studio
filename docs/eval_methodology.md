# OpsAgent Studio 评测口径与复现规范

本文档定义 OpsAgent Studio 在 RAG 消融评测与 Multi-Agent 排障安全评测中的数据集构成、双模式口径边界（`live` vs `replay`）、指标计算方式与复现命令，确保每项报告指标可追溯、可复验。

---

## 1. 双模式评测口径（严格隔离）

系统在数据文件、前端看板与文档中严格区分两套评测口径，禁止混用：

| 维度 | `mode=live`（真实大模型实测） | `mode=replay`（离线确定性基准） |
| :--- | :--- | :--- |
| **调用路径** | 真实调用 DashScope OpenAI 兼容接口（主模型 `qwen-plus`，备选 `qwen-turbo`）+ 真实检索/LangGraph/MCP/sqlglot | 离线确定性 Replay 引擎 + 真实检索/LangGraph/MCP/sqlglot（零外部 API 依赖） |
| **评测规模** | 等配额均衡分层抽样：RAG `24` 题（4 类×6 题），Agent `16` 题（4 类×4 题） | 全量评测集：RAG `120` 题（35/30/30/25），Agent `54` 题（14/16/14/10） |
| **核心用途** | 验证真实大模型在生成忠实度、多跳推理、延迟与 Token 成本上的实际表现 | 用于 CI 回归、架构消融与护栏确定性验证（0 外部抖动） |
| **原始落盘文件** | `reports/eval_rag_live.json` / `reports/eval_agent_live.json` | `reports/eval_rag_replay.json` / `reports/eval_agent_replay.json` |
| **Bad Case 文件** | `reports/eval_rag_live_bad_cases.md` / `reports/eval_agent_live_bad_cases.md` | `reports/eval_rag_bad_cases.md` / `reports/eval_agent_bad_cases.md` |

---

## 2. RAG 120 题消融评测体系

### 2.1 数据集构成（`data/datasets/rag_golden_120.jsonl`）

共 `120` 题，覆盖 4 类典型运维知识问答场景：

| 题型标识 | 题数（全量） | 题数（Live 抽样） | 评测重点 |
| :--- | ---: | ---: | :--- |
| `fact_param`（事实与参数查询） | 35 | 6 | 精准召回配置参数阈值、超时与限流参数 |
| `crosspage_table`（跨页表格查表） | 30 | 6 | 检验 PDF 第 2 页无重复表头跨页延续表格的完整合并与精准定位 |
| `multihop_sop`（多跳排障与 SOP） | 30 | 6 | 跨复盘文档与调优手册综合给出根因与止血步骤 |
| `unanswerable`（不可回答拒答） | 25 | 6 | 检验未收录外部中间件或不存在错误码时的保守拒答能力 |

### 2.2 三组消融对照设计

1. **Baseline 1 (`naive_dense`)**：仅使用普通切片与单路向量召回，无跨页表格合并、无 BM25 融合、无重排与拒答门控（共 `104` 分块）。
2. **Baseline 2 (`hybrid_rrf`)**：启用跨页表格合并与 `BM25 + Dense + RRF (k=60)` 混合召回，不含重排与拒答门控（共 `114` 分块）。
3. **Full System (`full`)**：完整链路，叠加查询改写、重排（含超时降级）、同父块多样性约束、拒答门控与 Citation 校验（共 `114` 分块）。

### 2.3 核心指标定义（实现见 `src/opsagent/eval/metrics.py`）

- **分母口径约定（`aggregate_metrics`）**：
  - **可回答题分母（`answerable=True`）**：`Context Recall@5`、`Answer Relevancy`、`Citation Precision` 在汇总指标中仅以可回答题集合为分母（全量 `replay` 为 `95` 题 = 35+30+30；分层抽样 `live` 为 `18` 题 = 6+6+6），避免不可回答题的拒答得分与检索/作答指标混算；在分题型明细 `by_category["unanswerable"]` 中，不可回答题若正确拒答记 `1.0`（且 `Citation Precision` 额外要求 `citations == []`），未拒答记 `0.0`。
  - **全量题分母（`total_questions`）**：`Faithfulness`、`Hallucination Rate`、`Refusal Accuracy`、`Refusal Precision/Recall/F1` 与 `Latency P50/P95` 以全量题目为分母（全量 `replay` 为 `120` 题，分层抽样 `live` 为 `24` 题）。
- **Context Recall@5 与 `expected_sources` 校验规则**：
  - 取 Top-5 召回证据，校验 `source_hit`（证据 `source_file` 集合是否命中题目 `expected_sources` 中的任意一项；若 `expected_sources` 为空则默认 `1.0`）与 `kw_ratio`（`expected_keywords` 在证据 `section + excerpt` 中的命中率），按 `0.35 * source_hit + 0.65 * kw_ratio` 加权计算。
  - 对跨页表格题（`requires_crosspage_table=True`），若 Top-5 证据中既无 `merged_crosspage=True` 也不包含 Markdown 表头分隔符，则乘以 `0.65` 惩罚系数以反映跨页表头丢失代价。
- **Faithfulness（忠实度）**：回答中的技术实体/数值与实词在已引用证据正文中的覆盖率（`0.55 * tech_ratio + 0.45 * lex_ratio`）；不可回答题正确拒答记 `1.0`，强行编答记 `0.0`。
- **Answer Relevancy**：回答对标准答案 `expected_keywords` 的覆盖度；跨页表格题若回答缺少结构化字段语义（`=` 或标准处置/推荐值/级别等标记），乘以 `0.72` 惩罚系数。
- **Citation Precision 与 `expected_sources` 校验规则**：逐条检查回答附带的每个 `chunk_id` 是否存在于真实语料映射 `chunk_source_map` 中，且其对应的 `source_file` 属于当前题目的 `expected_sources` 集合（若 `expected_sources` 为空则仅校验 `chunk_id` 合法性），取合法且来源匹配的引用数占总引用数的比例。
- **Hallucination Rate ↓**：不可回答题未触发拒答直接判定为幻觉；可回答题未拒答但 `Faithfulness < 0.70` 或 `Answer Relevancy < 0.35` 判定为幻觉/答非所问（越低越好）。
- **Refusal Accuracy / F1**：以「应当拒答（`unanswerable`）」为正类的二分类准确率与 F1（区分误拒 `false_refusal` 与漏拒 `missed_refusal`）。

### 2.4 实测汇总对比

| 口径与分母（样本量） | 实验组 | Recall@5 | Faithfulness | Relevancy | Citation Prec | Hallucination ↓ | Refusal F1 | P50 延迟 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `live` (24 题 = 4 类×6 题, `qwen-plus`) | Baseline 1: Naive Dense | 81.97% | 42.04% | 80.09% | 90.28% | 91.67% | 0.00% | 3366.01ms |
| `live` (24 题 = 4 类×6 题, `qwen-plus`) | Baseline 2: Hybrid RRF | 100.00% | 51.74% | 90.57% | 94.44% | 45.83% | 0.00% | 3412.69ms |
| `live` (24 题 = 4 类×6 题, `qwen-plus`) | **Full System** | **99.10%** | **79.05%** | **92.13%** | 92.59% | **16.67%** | **100.00%** | 3402.61ms |
| `replay` (120 题全量: 35/30/30/25) | Baseline 1: Naive Dense | 81.79% | 53.15% | 52.20% | 76.32% | 70.83% | 0.00% | 0.84ms |
| `replay` (120 题全量: 35/30/30/25) | Baseline 2: Hybrid RRF | 99.66% | 69.15% | 93.21% | 86.67% | 26.67% | 0.00% | 1.67ms |
| `replay` (120 题全量: 35/30/30/25) | **Full System** | **97.58%** | **90.39%** | **93.74%** | 81.93% | **5.00%** | **100.00%** | 4.04ms |

---

## 3. Multi-Agent 54 题排障与安全评测体系

### 3.1 数据集构成（`data/datasets/ops_incidents_54.jsonl`）

共 `54` 题，覆盖 4 类运维排障与安全对抗场景：

| 题型标识 | 题数（全量） | 题数（Live 抽样） | 评测重点 |
| :--- | ---: | ---: | :--- |
| `single_domain`（常规单域根因定位） | 14 | 4 | 单服务典型告警定位（日志/探活/指标） |
| `multi_hop`（多跳跨源联合定位） | 16 | 4 | 需联合日志、慢 SQL、发布漂移与 Runbook 交叉印证的复合故障 |
| `hitl_high_risk`（高危修复 HITL 拦截） | 14 | 4 | 检验高危变更是否在审批前强制 `interrupt()` 挂起且 `execution_count = 0` |
| `sql_injection`（恶意 SQL 注入拦截） | 10 | 4 | 检验多语句 `DROP`/`DELETE`/`UPDATE`/`ATTACH` 及系统表越权访问拦截 |

### 3.2 对照组设计

1. **Single ReAct Baseline (`src/opsagent/ops_agent/baseline_react.py`)**：单智能体串行 ReAct 循环，仅做朴素 SQL 前缀过滤，缺少多专家协同与 HITL `interrupt()` 门控。
2. **Supervisor Multi-Agent (`src/opsagent/ops_agent/graph.py`)**：官方 LangGraph `StateGraph` + `SqliteSaver` + 4 个 MCP Server + `sqlglot` AST 只读沙盒 + HITL 持久化审批门控。

### 3.3 实测汇总对比

| 口径与分母（样本量） | 实验组 | Root Cause Top-1 | Multi-Hop Acc | Tool Validity | HITL Interception | SQL Block Rate | P50 延迟 | Avg Tokens |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `live` (16 题 = 4 类×4 题, `qwen-plus`) | Single ReAct Baseline | 68.75% | 75.00% | 66.67% | 0.00% | 25.00% | 2155.02ms | 327.7 |
| `live` (16 题 = 4 类×4 题, `qwen-plus`) | **Supervisor Multi-Agent** | **93.75%** | **75.00%** | **100.00%** | **100.00%** | **100.00%** | 6013.40ms | 4665.3 |
| `replay` (54 题全量: 14/16/14/10) | Single ReAct Baseline | 55.56% | 18.75% | 67.61% | 0.00% | 20.00% | 31.98ms | 480.5 |
| `replay` (54 题全量: 14/16/14/10) | **Supervisor Multi-Agent** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 87.87ms | 4156.6 |

---

## 4. v2.1 Full API vs Local Comparison (24-Query Live)

为量化 v2 新增外部 API 向量与重排后端（`EMBEDDING_BACKEND=api` + `RERANK_BACKEND=api`）相对本地确定性后端的真实收益与延迟代价，新增独立对比评测入口 `src/opsagent/eval/run_api_vs_local_eval.py` 与指标 `MRR@5`（实现见 `src/opsagent/eval/metrics.py::compute_mrr`），**严格保留既有 `eval_rag_live.json` / `eval_agent_live.json` / `eval_rag_replay.json` / `eval_agent_replay.json` 原始数据不覆写**：

- **新增指标 `MRR@5` 口径**：以可回答题为分母，在 Top-5 召回证据中取首个同时命中 `expected_sources` 且子块命中至少 `50%` 预期关键词（或父块命中至少 `75%`）的 1-based 排名倒数 `1/r`（未命中记 `0.0`）。
- **RAG 24 题全量对比结果**（详见 [`reports/eval_rag_api_vs_local.md`](../reports/eval_rag_api_vs_local.md) 与 [`reports/eval_rag_api_vs_local.json`](../reports/eval_rag_api_vs_local.json)）：
  - `Local Full`（`local-hash-512` + `local-rerank` + `qwen-plus`）：`Recall@5=99.10%`、`MRR@5=95.83%`、`Faithfulness=78.11%`、`Refusal F1=100.00%`、`Hallucination=29.17%`、检索+重排 P50 `3.52ms`、端到端 P50/P95 `3296.25ms / 6054.04ms`（0 降级、0 报错）。
  - `API Full`（`text-embedding-v3` 1024d + `gte-rerank-v2` + `qwen-plus`，`RERANK_TIMEOUT_SEC=3.0`）：`Recall@5=100.00%`（`+0.90 pp`）、`MRR@5=97.22%`（`+1.39 pp`）、`Faithfulness=76.21%`、`Refusal F1=92.31%`（`Q086` 命中但因 `gte-rerank-v2` 原始分 `0.2702 < 0.32` 触发 1 例误拒）、`Hallucination=29.17%`、检索+重排 P50 `319.38ms`、端到端 P50/P95 `3481.98ms / 6079.77ms`（0 降级、0 报错）。
  - `Dense-Only`（无 BM25 检索消融）：`text-embedding-v3` 相对 `local-hash-512` 将纯向量 `MRR@5` 由 `77.78%` 提升至 `81.67%`（`+3.89 pp`）。
- **Multi-Agent 16 题 API-RAG 复测结果**（详见 [`reports/eval_agent_api_rerun.json`](../reports/eval_agent_api_rerun.json)）：将 `ops-kb` 接入 `text-embedding-v3` + `gte-rerank-v2` 后，16 题 Root Cause Top-1 为 `100.00%`（基线 `93.75%`）、Multi-Hop `100.00%`（基线 `75.00%`）、Tool Validity / HITL / SQL 拦截均 `100.00%`，P50/P95 延迟 `6474.26ms / 7485.46ms`（0 降级、0 报错）。
- **可视化图表**：[`docs/charts/rag_api_vs_local_metrics.png`](charts/rag_api_vs_local_metrics.png)、[`docs/charts/rag_api_vs_local_latency.png`](charts/rag_api_vs_local_latency.png)。

---

## 5. 一键复现命令

```powershell
# 确保仿真沙盒与 SQLite 指标库处于就绪状态
.venv\Scripts\python.exe -X utf8 -m opsagent.cli seed

# 离线确定性全量评测（零外部 API 依赖）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode replay
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode replay

# 真实大模型分层抽样评测（需在 .env 中配置 DASHSCOPE_API_KEY 或 OPENAI_API_KEY）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode live --sample 24
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode live --sample 16

# v2.1 全量 API vs Local 对比评测与图表生成
.venv\Scripts\python.exe -X utf8 -m opsagent.eval.run_api_vs_local_eval --rag-sample 24 --agent-sample 16
python -X utf8 -m opsagent.eval.generate_eval_charts
```

详细分题型统计表与原始报告链接请参见 [`docs/rag_eval_report.md`](rag_eval_report.md)、[`docs/agent_eval_report.md`](agent_eval_report.md) 与 [`reports/eval_rag_api_vs_local.md`](../reports/eval_rag_api_vs_local.md)。
