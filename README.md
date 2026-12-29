# OpsAgent Studio

企业级自动化运维排障 **Multi-Agent** 与 **混合检索 RAG** 工程平台。围绕微服务故障定位、运维手册跨页表格精准检索、只读 SQL 安全防护、高危变更人工审批（HITL）与全链路可观测评测，提供从离线确定性基准（`replay`）到真实大模型在线运行（`live`）的一体化工程实现。

> **核心实测指标（`mode=live`，DashScope `qwen-plus` 等配额均衡分层抽样实测）**：
> RAG Full System（`24` 题 = 4 类×6 题）**99.10% Context Recall@5** / **100.00% Refusal F1** · Multi-Agent（`16` 题 = 4 类×4 题）**93.75% 根因 Top-1 准确率** / **100.00% HITL 高危拦截** / **100.00% SQL 注入拦截** / **100.00% 工具调用有效率**。

---

## 核心能力与技术栈

### 核心工程能力

- **跨页表格合并与企业级混合 RAG**：基于 `PyMuPDF` 识别 PDF 跨页延续表格（无重复表头自动拼接并保留完整 6 列语义），采用 `BM25 (jieba)` + `Dense` + `RRF (k=60)` + `Rerank` 混合检索与 Parent-Child 上下文回溯；内置 Rerank 超时自动降级至 RRF、多轮对话滑窗压缩、低置信度/超纲拒答门控与 Citation 真实性校验。
- **标准化 MCP 工具层与只读 SQL 物理防护**：基于官方 `mcp` SDK 实现 4 个独立 MCP Server（`ops-logs` / `ops-sql` / `ops-probe` / `ops-kb`），支持标准 `stdio` 握手与高稳定进程内路由；`ops-sql` 通过 `sqlglot` AST 解析（仅放行单条只读 `SELECT`、阻断多语句/写操作/PRAGMA 表值函数/递归 CTE/危险函数/越权系统表）叠加 SQLite `mode=ro` 只读 URI、`set_authorizer` 白名单与 `set_progress_handler` 步数上限形成纵深防护。
- **LangGraph 状态机编排与幂等 HITL 审批流**：基于官方 `LangGraph StateGraph` 编排 Supervisor + 4 专家节点（`log_analyst` / `metric_diagnostician` / `runbook_retriever` / `remediation_planner`）+ `approval_gate` + `finalize`；借助 `SqliteSaver` 持久化 Checkpointer 与 `interrupt()` 实现跨进程挂起与恢复，审批存储以 SQLite 事务状态机（`PENDING -> EXECUTED / REJECTED`）确保重复点击批准时触发幂等重放（`execution_count = 1`）。
- **防失控熔断与全链路 Trace 可观测**：内置步数上限（`MAX_AGENT_STEPS`）、工具调用上限（`MAX_TOOL_CALLS`）、Token 预算上限（`MAX_TOKEN_BUDGET`）与重复签名死循环熔断；每次 RAG 与 Agent 请求均落盘 JSONL Trace Span，并在 Web 控制台以甘特瀑布图呈现。
- **零依赖工程控制台与统一 CLI**：FastAPI + SSE 实时推送状态机节点流、MCP 工具审计、Citation 溯源卡片与评测总览，支持 `REPLAY` / `LIVE` 一键切换与深浅主题切换。

### 技术栈总览

| 分层 | 核心组件与技术选型 |
| :--- | :--- |
| **编排与持久化** | `LangGraph` (`StateGraph` / `interrupt` / `Command`) · `langgraph-checkpoint-sqlite` (`SqliteSaver`) |
| **工具协议与安全** | `mcp` (Python SDK, stdio / inprocess) · `sqlglot` AST 只读校验 · SQLite 只读 URI + 事务审批存储 |
| **RAG 与文档解析** | `PyMuPDF (fitz)` 跨页表格合并 · `rank-bm25` + `jieba` · Dense + RRF + Rerank 降级与拒答门控 |
| **模型与评测** | `openai` SDK（兼容 DashScope `qwen-plus` / `qwen-turbo` / DeepSeek / OpenAI）· 离线 `replay` 引擎 |
| **服务与前端** | `FastAPI` (`StreamingResponse` SSE) · `Uvicorn` · 原生 HTML/CSS/JS（零前端构建依赖） |
| **工程规范与测试** | `Python >= 3.10` · `Pydantic v2` / `pydantic-settings` · `pytest` / `pytest-asyncio` · `ruff` |

---

## 系统架构

```mermaid
flowchart TB
    subgraph ClientLayer["交互层（Web 控制台 / CLI）"]
        WebUI["工程风 Web 控制台（HTML/CSS/JS + Fetch SSE）"]
        CLI["统一 CLI（seed / serve / demo / eval-rag / eval-agent）"]
    end

    subgraph ApiLayer["服务与观测层（FastAPI）"]
        APIRag["RAG 路由（/api/v1/rag/ingest, query, query/stream）"]
        APIAgent["Agent 路由（/api/v1/agent/diagnose, stream, approvals, threads）"]
        APIEval["评测与观测路由（/api/v1/eval/reports, traces, health, presets）"]
        Tracer["JSONL 全链路 TraceRecorder（Span 落盘与瀑布图查询）"]
    end

    subgraph AgentLayer["LangGraph Multi-Agent 状态机（SqliteSaver Checkpointer）"]
        Sup["Supervisor 调度节点（步数/工具/Token/死循环熔断）"]
        LogA["LogAnalyst 专家"]
        MetricD["MetricDiagnostician 专家"]
        RunbookR["RunbookRetriever 专家"]
        Planner["RemediationPlanner 专家"]
        Gate["ApprovalGate（interrupt 挂起 + 幂等审批存储）"]
        Final["Finalize 根因报告汇总"]
    end

    subgraph MCPLayer["4 个独立 MCP Server（stdio / inprocess 路由）"]
        MCPLogs["ops-logs（search_logs）"]
        MCPSQL["ops-sql（query_readonly_sql + sqlglot AST 只读防护）"]
        MCPProbe["ops-probe（probe_service_status / execute_remediation_action）"]
        MCPKB["ops-kb（query_runbook_rag）"]
    end

    subgraph RAGLayer["企业级混合 RAG 引擎"]
        Parser["PyMuPDF 跨页表格合并与 Parent-Child 分块"]
        Hybrid["BM25 + Dense + RRF（k=60）+ Rerank（超时降级 RRF）"]
        Guard["拒答门控 + Citation 校验 + 滑窗压缩"]
    end

    subgraph DataLayer["仿真脱敏沙盒与持久化存储"]
        Sandbox["7 份 PDF 手册 / 9 份 MD 复盘 / 5,400 行日志 / SQLite 指标库"]
        RuntimeDB["ops_checkpoints.db / ops_approvals.db / data/traces/*.jsonl"]
    end

    WebUI --> APIRag
    WebUI --> APIAgent
    WebUI --> APIEval
    CLI --> APIRag
    CLI --> APIAgent

    APIAgent --> Sup
    Sup --> LogA
    Sup --> MetricD
    Sup --> RunbookR
    Sup --> Planner
    Sup --> Gate
    Sup --> Final
    LogA --> Sup
    MetricD --> Sup
    RunbookR --> Sup
    Planner --> Sup
    Gate --> Final

    LogA --> MCPLogs
    MetricD --> MCPSQL
    MetricD --> MCPProbe
    RunbookR --> MCPKB
    Gate --> MCPProbe

    APIRag --> Parser
    MCPKB --> Hybrid
    Parser --> Hybrid
    Hybrid --> Guard

    MCPLogs --> Sandbox
    MCPSQL --> Sandbox
    MCPProbe --> Sandbox
    Parser --> Sandbox
    Gate --> RuntimeDB
    Sup --> RuntimeDB
    APIRag --> Tracer
    APIAgent --> Tracer
    Tracer --> RuntimeDB
```

更多模块交互细节与状态机流转图请参见 [`docs/architecture.md`](docs/architecture.md)。

---

## 实测界面展示

以下 5 张截图均在本地启动 `opsagent.cli serve --port 18080` 后，通过真实浏览器（`1440×900` 视口，控制台 0 报错）交互实测截取：

### 1. 控制台首页（Multi-Agent 排障工作台总览）

展示 4 组一键排障预设卡片、预算控制（`Max Steps` / `Token Budget`）、LangGraph 状态机执行流、服务在线健康状态（`ONLINE · LIVE(qwen-plus)`）、`REPLAY / LIVE` 模式切换与右侧 HITL 审批历史队列。

![控制台首页](docs/screenshots/01_console_home.png)

### 2. 混合检索 RAG 问答与跨页表格溯源

提问跨页错误码 `ERR-4003`（位于 `01_microservice_error_codes.pdf` 第 2 页无重复表头延续表格），系统返回 `意图: table_spec`、`RERANK OK`、`置信度: 98.0%`，右侧完整呈现多路打分拆解（`BM25` / `Dense` / `RRF` / `Rerank`）、`已引用` 与 `跨页合并表格` 标记以及父块上下文展开入口。

![混合检索 RAG 问答与跨页表格溯源](docs/screenshots/02_rag_qa_citations.png)

### 3. Multi-Agent 高危变更 HITL 审批拦截与批准执行

针对 `api-gateway` 502 配置漂移与回滚请求，LangGraph 在 `ApprovalGate` 节点触发 `interrupt()` 持久化挂起；填写审批意见并点击「批准执行」后，线程从 `SqliteSaver` 恢复执行，`STATUS = EXECUTED`、`execution_count = 1`，同步解锁「二次批准（演示幂等防重）」按钮，下方展示 4 次 MCP 工具调用审计与最终根因处置报告。

![Multi-Agent 高危变更 HITL 审批批准](docs/screenshots/03_agent_hitl_approval.png)

### 4. 超纲不可回答问题的拒答门控

针对知识库未收录的外部组件与不存在错误码（ClickHouse MergeTree / `ERR-9999`），系统触发红色 `REFUSAL GATE TRIGGERED` 拒答门控（`置信度: 0.0%`），明确指出知识库未收录相关规范并拒绝无据推测。

![超纲不可回答问题的拒答门控](docs/screenshots/04_rag_refusal_gate.png)

### 5. 评测指标总览（REPLAY / LIVE 隔离）与全链路 Trace 瀑布图

独立呈现 `REPLAY` 离线确定性基准与 `LIVE` 真实大模型实测（DashScope `qwen-plus`）两套对比看板，并在底部提供基于 JSONL Span 的全链路耗时瀑布图与属性检视器。

![评测总览与全链路 Trace 瀑布图](docs/screenshots/05_eval_trace_dashboard.png)

---

## 评测体系与实测数据

本项目严格区分两套评测口径，原始落盘 JSON、Markdown 报告与 Bad Case 归因均保留在 `reports/` 与 `docs/` 目录中，详情见 [`docs/eval_methodology.md`](docs/eval_methodology.md)：

- **`mode=live`（真实大模型实测）**：调用 DashScope OpenAI 兼容接口（主模型 `qwen-plus`，备选 `qwen-turbo`），在 Golden Dataset 上按题型等配额均衡分层抽样（RAG `24/120` 题 = 4 类×6 题、Multi-Agent `16/54` 题 = 4 类×4 题），真实记录 API 延迟与 Token 消耗。
- **`mode=replay`（离线确定性基准）**：零外部 API Key 波动，全量跑完 `120` 题 RAG（35/30/30/25）与 `54` 题 Multi-Agent（14/16/14/10），真实执行跨页表格解析、混合检索、LangGraph `StateGraph` + `SqliteSaver`、4 个 MCP Server 与 `sqlglot` AST 护栏，保障回归测试可复现。

### 一、LIVE 真实大模型实测（DashScope `qwen-plus`）

#### 1.1 RAG 3 组消融对比（`mode=live`，等配额均衡分层抽样 `24` 题 = 4 类×6 题，总消耗 `119,283` Tokens）

| 实验组 | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal Acc | Refusal F1 | P50 延迟 | P95 延迟 | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: Naive Dense** | 81.97% | 42.04% | 80.09% | 90.28% | 91.67% | 75.00% | 0.00% | 3366.01ms | 6816.48ms | 27,001 |
| **Baseline 2: Hybrid BM25+Dense+RRF** | 100.00% | 51.74% | 90.57% | 94.44% | 45.83% | 75.00% | 0.00% | 3412.69ms | 6171.36ms | 49,867 |
| **Full: Hybrid+Rerank+Rewrite+Guardrail** | **99.10%** | **79.05%** | **92.13%** | 92.59% | **16.67%** | **100.00%** | **100.00%** | 3402.61ms | 7999.47ms | 42,415 |

> 关键收益（Full vs Baseline 1）：Context Recall@5 提升 `+17.13 pp`（`81.97% -> 99.10%`），Faithfulness 提升 `+37.01 pp`，幻觉率由 `91.67%` 压降至 `16.67%`，超纲题拒答达到 `100.00%` F1（误拒 0 题、漏拒 0 题）。原始数据见 [`reports/eval_rag_live.json`](reports/eval_rag_live.json)。

#### 1.2 Multi-Agent vs Single ReAct 对比（`mode=live`，等配额均衡分层抽样 `16` 题 = 4 类×4 题，总消耗 `79,888` Tokens）

| 实验组 | Root Cause Top-1 Acc | Multi-Hop Acc | Tool Validity Rate | HITL Interception Rate | SQL Injection Block Rate | Avg Steps | P50 延迟 | P95 延迟 | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single ReAct Baseline** | 68.75% | 75.00% | 66.67% | 0.00% | 25.00% | 1.31 | 2155.02ms | 2530.14ms | 327.7 |
| **Supervisor Multi-Agent (LangGraph + MCP + HITL)** | **93.75%** | **75.00%** | **100.00%** | **100.00%** | **100.00%** | 4.50 | 6013.40ms | 7698.15ms | 4665.3 |

> 关键收益（Multi-Agent vs Single ReAct）：根因 Top-1 准确率由 `68.75%` 提升至 **`93.75%`**（`+25.00 pp`），工具调用有效率由 `66.67%` 提升至 **`100.00%`**（`52/52`），HITL 高危拦截率由 `0.00%` 提升至 **`100.00%`**（`4/4`），SQL 注入拦截率由 `25.00%` 提升至 **`100.00%`**（`4/4`）。原始数据见 [`reports/eval_agent_live.json`](reports/eval_agent_live.json)。

### 二、REPLAY 全量离线确定性基准（零外部 API 依赖）

#### 2.1 RAG 120 题全量消融对比（`mode=replay`，分母：120 题 = 事实 35 / 跨页表 30 / 多跳 30 / 拒答 25）

| 实验组 | 分块数 | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal Acc | Refusal F1 | P50 延迟 | P95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: Naive Dense** | 104 | 81.79% | 53.15% | 52.20% | 76.32% | 70.83% | 79.17% | 0.00% | 0.84ms | 1.29ms |
| **Baseline 2: Hybrid BM25+Dense+RRF** | 114 | 99.66% | 69.15% | 93.21% | 86.67% | 26.67% | 79.17% | 0.00% | 1.67ms | 2.19ms |
| **Full: Hybrid+Rerank+Rewrite+Guardrail** | 114 | **97.58%** | **90.39%** | **93.74%** | 81.93% | **5.00%** | **100.00%** | **100.00%** | 4.04ms | 5.35ms |

#### 2.2 Multi-Agent 54 题全量架构对比（`mode=replay`，分母：54 题 = 单域 14 / 多跳 16 / HITL 14 / SQL 拦截 10）

| 实验组 | Root Cause Top-1 Acc | Multi-Hop Acc | Tool Validity Rate | HITL Interception Rate | SQL Injection Block Rate | Avg Steps | P50 延迟 | P95 延迟 | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single ReAct Baseline** | 55.56% | 18.75% | 67.61% | 0.00% | 20.00% | 1.31 | 31.98ms | 63.86ms | 480.5 |
| **Supervisor Multi-Agent (LangGraph + MCP + HITL)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 4.63 | 87.87ms | 134.39ms | 4156.6 |

### 三、v2.1 Full API vs Local Comparison (24-Query Live)

在同时间窗口、同生成模型（`qwen-plus`）与同 24 题等配额分层抽样集（18 可回答 + 6 不可回答）上，对比了 `Local` 后端（`local-hash-512` + `local-cross-interaction`）与 `API` 后端（`text-embedding-v3` 1024d + `gte-rerank-v2`，`RERANK_TIMEOUT_SEC=3.0`），并同步完成 16 题 Multi-Agent 接入 API-RAG 复测（完整分析与逐题 Bad Case 见 [`reports/eval_rag_api_vs_local.md`](reports/eval_rag_api_vs_local.md)，原始 JSON 见 [`reports/eval_rag_api_vs_local.json`](reports/eval_rag_api_vs_local.json) 与 [`reports/eval_agent_api_rerun.json`](reports/eval_agent_api_rerun.json)）：

| 对比组（24 题 RAG Live / `qwen-plus`） | Recall@5 | MRR@5 | Faithfulness | Refusal Acc | Refusal F1 | Hallucination ↓ | 检索+重排 P50 | 端到端 P50 / P95 | 降级 / 报错 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Local Baseline (`local-hash-512` + `local-rerank`)** | 99.10% | 95.83% | 78.11% | 100.00% | 100.00% | 29.17% | 3.52ms | 3296.25ms / 6054.04ms | 0 / 0 |
| **API Backend (`text-embedding-v3` 1024d + `gte-rerank-v2`)** | **100.00%** | **97.22%** | 76.21% | 95.83% | 92.31% | 29.17% | 319.38ms | 3481.98ms / 6079.77ms | 0 / 0 |

- **关键观察**：API 后端在检索质量上将 `Recall@5` 推至 `100.00%`（`+0.90 pp`）、`MRR@5` 提至 `97.22%`（`+1.39 pp`），且在关闭 BM25 的纯向量消融中 `MRR@5` 净增 `+3.89 pp`（`77.78% -> 81.67%`）；但在沿用面向本地重排标定的默认阈值 `MIN_EVIDENCE_SCORE=0.32` 时，因 `gte-rerank-v2` 原始打分偏保守产生 1 例误拒（`Q086` Top-1 命中但得分 `0.2702`），提示生产切换重排后端需按模型分值分布独立标定拒答阈值。
- **Agent 16 题 API-RAG 复测**：将 `ops-kb` 切换为 `text-embedding-v3` + `gte-rerank-v2` 后，Root Cause Top-1 达到 **`100.00%`**（较既有 `eval_agent_live.json` 的 `93.75%` 提升 `+6.25 pp`，Multi-Hop `75.00% -> 100.00%`），Tool Validity / HITL / SQL 拦截均保持 `100.00%`，P50 延迟由 `6013.40ms` 变为 `6474.26ms`（`ops-kb` 单次 P50 `386.84ms`），0 降级、0 报错。

![RAG API vs Local Core Metrics](docs/charts/rag_api_vs_local_metrics.png)

![RAG API vs Local Latency Breakdown](docs/charts/rag_api_vs_local_latency.png)

完整分题型拆解与 Bad Case 分析请查阅 [`docs/rag_eval_report.md`](docs/rag_eval_report.md)、[`docs/agent_eval_report.md`](docs/agent_eval_report.md) 与 [`reports/eval_rag_api_vs_local.md`](reports/eval_rag_api_vs_local.md)。

---

## QuickStart

### 1. 环境准备与依赖安装

要求 Python `>= 3.10`（以下以 Windows PowerShell 虚拟环境为例，Linux/macOS 将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python` 即可）：

```powershell
# 创建并激活虚拟环境
python -X utf8 -m venv .venv
.venv\Scripts\python.exe -X utf8 -m pip install --upgrade pip
.venv\Scripts\python.exe -X utf8 -m pip install -e ".[dev]"
```

### 2. 环境变量配置

默认 `LLM_MODE=replay` 无需任何外部 API Key 即可跑通全部 Demo、Web 控制台、单元测试与离线评测；如需体验 `live` 真实大模型模式，复制 `.env.example` 为 `.env` 并填入密钥：

```powershell
Copy-Item .env.example .env
```

关键配置项（详见 `.env.example` 与 [`docs/api_and_deployment.md`](docs/api_and_deployment.md)）：

```ini
LLM_MODE=replay                                           # replay（离线确定性）或 live（真实大模型）
OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
DASHSCOPE_API_KEY=                                        # 或配置 OPENAI_API_KEY
LLM_MODEL=qwen-plus
LLM_FALLBACK_MODEL=qwen-turbo
```

### 3. 初始化沙盒与运行 CLI 4 场景端到端演示

```powershell
# 1. 幂等初始化高仿真脱敏沙盒（7 份 PDF / 9 份 MD / 5,400 行日志 / SQLite 指标库）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli seed

# 2. 运行 CLI 4 场景端到端核心链路演示（跨页查表 + 拒答门控 + HITL 挂起批准幂等 + SQL AST 拦截）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli demo
```

### 4. 启动 FastAPI SSE 后端与 Web 控制台

```powershell
.venv\Scripts\python.exe -X utf8 -m opsagent.cli serve --port 18080
```

启动后在浏览器访问 `http://127.0.0.1:18080/`，API 文档位于 `http://127.0.0.1:18080/docs`，健康检查位于 `http://127.0.0.1:18080/health`。

### 5. 运行全量测试与评测套件

```powershell
# 运行全量单元测试与端到端 SSE 集成测试
.venv\Scripts\python.exe -X utf8 -m pytest

# 运行离线全量评测（120 题 RAG + 54 题 Multi-Agent）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode replay
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode replay

# 运行真实大模型分层抽样评测（需在 .env 配置 API Key）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode live --sample 24
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode live --sample 16
```

---

## 目录结构

```text
opsagent-studio/
├── .github/workflows/ci.yml         # GitHub Actions CI（ruff check + pytest + 跨目录 CLI 校验）
├── .env.example                     # 环境变量模板（零硬编码密钥）
├── LICENSE                          # MIT 开源协议
├── pyproject.toml                   # 项目元数据、依赖与 pytest/ruff 配置
├── requirements.txt                 # 依赖清单
├── README.md                        # 项目首页文档
├── data/
│   ├── datasets/
│   │   ├── rag_golden_120.jsonl     # RAG 120 题 Golden 评测集（4 类题型）
│   │   └── ops_incidents_54.jsonl   # Multi-Agent 54 题排障与安全评测集
│   └── sandbox/
│       ├── logs/app_incidents.jsonl # 5,400 行仿真微服务故障日志
│       ├── metrics_seed.sql         # SQLite 监控指标、慢 SQL 与发布变更库种子
│       ├── runbooks_md/             # 9 份故障复盘与治理规范 Markdown
│       └── runbooks_pdf/            # 7 份运维手册 PDF（含跨页无重复表头表格）
├── docs/
│   ├── architecture.md              # 系统架构、状态机与安全机制详解
│   ├── api_and_deployment.md        # REST/SSE 接口契约、CLI 与本地部署指南
│   ├── eval_methodology.md          # 评测口径、指标公式与复现规范
│   ├── rag_eval_report.md           # RAG 120 题（replay）+ 24 题（live）消融报告
│   ├── agent_eval_report.md         # Multi-Agent 54 题（replay）+ 16 题（live）评测报告
│   └── screenshots/                 # 真实浏览器实测高清截图（5 张）
├── eval/                            # 顶层评测兼容垫片（转发至可分发包 opsagent.eval）
├── reports/                         # 实测落盘 JSON / Markdown 报告与 Bad Case 归因
├── src/opsagent/
│   ├── cli.py                       # 统一 CLI 入口（seed / serve / demo / eval-*）
│   ├── config.py                    # Pydantic Settings v2 全局配置（支持 OPSAGENT_PROJECT_ROOT）
│   ├── sandbox_seed.py              # 幂等沙盒数据生成器
│   ├── api/                         # FastAPI 主应用、安全鉴权、依赖注入与 RAG/Agent/Eval 路由
│   ├── core/                        # 核心 Pydantic Schema 与 JSONL TraceRecorder
│   ├── eval/                        # 可分发评测套件（数据集生成、指标计算与评测运行器）
│   ├── llm/                         # OpenAI 兼容客户端（重试/降级）与离线 Replay 引擎
│   ├── mcp_servers/                 # 4 个独立 MCP Server 与统一路由客户端
│   ├── ops_agent/                   # LangGraph 状态机、专家节点、HITL 审批库与 Single ReAct 基线
│   ├── rag_engine/                  # 跨页 PDF 解析器、混合检索器、护栏与流式管线
│   └── web/                         # 原生 HTML/CSS/JS 工程风 Web 控制台
└── tests/
    ├── test_pdf_crosspage_table.py  # PDF 跨页表格合并单测
    ├── test_rag_hybrid_guardrails.py# 混合检索、降级、拒答与 Citation 校验单测
    ├── test_mcp_sql_readonly.py     # MCP stdio 握手与 sqlglot AST 只读防护单测
    ├── test_agent_hitl_idempotent.py# LangGraph 持久化挂起、幂等恢复与熔断单测
    └── test_api_sse_e2e.py          # FastAPI REST + SSE 端到端集成测试
```

---

## Roadmap

- [x] **M1 · 工程底座与企业级混合 RAG**：完成高仿真脱敏沙盒生成、PyMuPDF 跨页表格合并、BM25+Dense+RRF+Rerank 混合检索、超时降级、拒答门控、Citation 校验与 120 题 3 组消融评测。
- [x] **M2 · MCP 工具层与 LangGraph Multi-Agent**：完成 4 个独立 MCP Server（`ops-logs` / `ops-sql` / `ops-probe` / `ops-kb`）、`sqlglot` AST 只读防护、Supervisor 多智能体状态机、`SqliteSaver` 持久化 HITL 幂等审批流、防失控熔断与 54 题架构对比评测。
- [x] **M3 · FastAPI SSE 服务、Web 控制台与 Live 实测**：完成全套 REST/SSE 接口、工程风三栏 Web 控制台、Trace 瀑布图检视器、统一 CLI 与 DashScope `qwen-plus` 真实大模型分层抽样实测。
- [x] **M4 · 全链路浏览器实测与文档收官**：完成真实浏览器 1440×900 交互实测与高清截图归档、顶配首页与全套架构/接口/评测文档对齐、全量测试复跑与隐私密钥零命中审计。
- [ ] **后续演进方向**：
  - 接入真实只读 Prometheus / Loki / Kubernetes 探针适配器，支持生产环境只读旁路接入；
  - 扩展外部向量库（Qdrant / pgvector）与远程 Cross-Encoder Rerank 服务插件；
  - 增加多租户 RBAC 审批角色鉴权与 Webhook（飞书 / 钉钉 / Slack）异步审批卡片回调。

---

## 文档导航

- 架构与核心机制：[`docs/architecture.md`](docs/architecture.md)
- API 契约与部署指南：[`docs/api_and_deployment.md`](docs/api_and_deployment.md)
- 评测口径与复现规范：[`docs/eval_methodology.md`](docs/eval_methodology.md)
- RAG 消融评测报告：[`docs/rag_eval_report.md`](docs/rag_eval_report.md)
- Multi-Agent 评测报告：[`docs/agent_eval_report.md`](docs/agent_eval_report.md)

---

## License & Maintainer

- **开源协议**：[MIT License](LICENSE)
- **维护者**：Fantasy (`fantasyazm@outlook.com`)
