# OpsAgent Studio 系统架构与核心机制说明

本文档说明 OpsAgent Studio 的分层架构、混合检索 RAG 管线、MCP 工具安全防护、LangGraph Multi-Agent 状态机、HITL 幂等审批流及全链路 Trace 观测机制，所有描述均与 `src/opsagent/` 当前实现保持一致。

---

## 1. 总体分层架构

```mermaid
flowchart LR
    UI["Web 控制台 / CLI"] --> API["FastAPI REST + SSE 服务"]
    API --> RAG["RAGPipeline 混合检索引擎"]
    API --> Agent["OpsAgentRunner (LangGraph StateGraph)"]
    Agent --> MCP["MCPToolManager 工具路由"]
    MCP --> Logs["ops-logs MCP Server"]
    MCP --> SQL["ops-sql MCP Server (sqlglot AST)"]
    MCP --> Probe["ops-probe MCP Server"]
    MCP --> KB["ops-kb MCP Server"]
    KB --> RAG
    RAG --> Sandbox["脱敏沙盒 (PDF / MD / 日志 / SQLite)"]
    Logs --> Sandbox
    SQL --> Sandbox
    Probe --> Sandbox
    Agent --> Ckpt["SqliteSaver (ops_checkpoints.db)"]
    Agent --> Appr["ApprovalStore (ops_approvals.db)"]
    API --> Trace["TraceRecorder (data/traces/*.jsonl)"]
```

各核心目录职责如下：

| 模块路径 | 职责说明 |
| :--- | :--- |
| `src/opsagent/rag_engine/` | PDF 跨页表格合并解析（`parser.py`）、BM25+Dense+RRF+Rerank 检索（`retriever.py`）、意图路由/滑窗/拒答/Citation 校验（`guardrails.py`）与流式问答管线（`pipeline.py`） |
| `src/opsagent/mcp_servers/` | 4 个独立 MCP Server（`log_server.py` / `sql_server.py` / `probe_server.py` / `kb_server.py`）及统一路由管理器（`client_manager.py`） |
| `src/opsagent/ops_agent/` | LangGraph 状态定义（`state.py`）、Supervisor 与专家节点（`nodes.py`）、图编译与中断恢复运行器（`graph.py`）、SQLite 事务审批存储（`approval_store.py`）及单智能体基线（`baseline_react.py`） |
| `src/opsagent/api/` | FastAPI 装配入口（`main.py`）、共享服务生命周期管理（`deps.py`）以及 `routers_rag.py` / `routers_agent.py` / `routers_eval.py` |
| `src/opsagent/core/` | 共享 Pydantic 模型（`schemas.py`）与 JSONL Trace Span 采集器（`tracing.py`） |
| `src/opsagent/llm/` | OpenAI 兼容异步/同步客户端（`client.py`，支持超时重试与主备模型降级）及离线确定性引擎（`replay.py`） |
| `src/opsagent/web/` | 原生 HTML/CSS/JS 三栏工程控制台（`index.html` / `style.css` / `app.js`） |

---

## 2. 混合检索 RAG 引擎机制

### 2.1 PDF 跨页表格合并与 Parent-Child 分块

在 `src/opsagent/rag_engine/parser.py` 中，针对运维手册常见的高密度错误码表跨页断裂问题：

1. 使用 `PyMuPDF`（`fitz`）逐页提取结构化表格与文本块；
2. 当下一页首部表格未重复表头但列数与上一页末尾表格一致时，自动将其识别为跨页延续表格，与首页表头合并并标注 `merged_crosspage=True` 及页码区间（如 `P1-P2`）；
3. 表格按行切分为细粒度 Child Chunk 供精准检索，同时绑定完整合并表格作为 Parent 上下文，前端支持一键展开完整跨页表。

### 2.2 多路召回、重排降级与防幻觉护栏

1. **意图路由与查询改写**：`guardrails.py` 将查询路由至 4 类意图枚举（`out_of_scope` / `table_spec` / `troubleshooting` / `runbook_lookup`），并结合滑窗历史压缩生成改写 Query，限制上下文总字符数不超过 `MAX_CONTEXT_CHARS`（默认 `4000`）。
2. **混合检索与 RRF 融合**：`BM25`（基于 `jieba` 分词与运维错误码正则保留）与 `Dense` 向量召回通过倒数排名融合（`RRF`，默认 `k=60`）汇聚候选。
3. **Rerank 超时降级与线程池复用**：重排阶段受 `RERANK_TIMEOUT_SEC`（默认 `1.5s`）约束，使用 `HybridRetriever` 实例级复用固定大小线程池（带 `close()` 生命周期回收），超时或异常时自动回退至 Hybrid RRF 排序，并在响应与前端状态栏输出 `degraded=True` 与降级原因。
4. **拒答门控与 Citation 校验**：当最高证据相关性低于 `MIN_EVIDENCE_SCORE`（默认 `0.32`）、命中知识库未收录的外部中间件、不存在的 3~5 位错误码（`ERR[-_]\d{3,5}`）或召回上下文未命中的特定技术配置参数/命令标识符时，直接触发拒答（`refused=True`）；非拒答回答必须通过 Citation 真实性校验，剔除幻觉引用 ID。

---

## 3. MCP 工具层与只读 SQL 安全护栏

系统注册 4 个独立 MCP Server（`src/opsagent/mcp_servers/client_manager.py`）：

| MCP Server | 暴露工具 | 核心能力与安全约束 |
| :--- | :--- | :--- |
| `ops-logs` | `search_logs` | 按服务名、日志级别、错误码与关键字检索 `app_incidents.jsonl` 并汇总错误码分布与 P95 延迟 |
| `ops-sql` | `query_readonly_sql` | `sqlglot` AST 语法树强校验 + SQLite `mode=ro` 只读连接 + 表白名单 + 行数上限限制 |
| `ops-probe` | `probe_service_status` / `execute_remediation_action` | 服务健康探活；高危变更执行强制校验 `approval_id` 状态机，未经人工审批拒绝执行 |
| `ops-kb` | `query_runbook_rag` | 桥接内部混合 RAG 引擎，向 Agent 提供带 Citation 的 Runbook 与复盘依据 |

### `ops-sql` 纵深只读防注入机制

1. **AST 静态白名单拦截**：使用 `sqlglot.parse` 解析 SQL，仅允许单条 `SELECT`/`UNION`；强制 `exp.Table.this` 为非空 `exp.Identifier`（阻断 `pragma_database_list()` / `pragma_table_info()` 等表值函数绕过）；阻断多语句分号拼接、写操作/DDL/PRAGMA/ATTACH、`WITH RECURSIVE` 递归 CTE、危险函数（`load_extension`/`randomblob`/`zeroblob`）以及 `sqlite_*` 系统表，拦截事件直接写入 `security_blocks` 与 Trace Span（`error_type=SQLGuardrailBlocked`）。
2. **连接层 Authorizer + 步数上限 + 只读 URI**：底层 SQLite 连接以只读 URI（`file:...?mode=ro`）叠加 `PRAGMA query_only = ON` 打开，并挂载 `set_authorizer` 严格白名单（仅放行 `SQLITE_SELECT`、允许业务表的 `SQLITE_READ` 与只读标量/聚合函数，拒绝 `SQLITE_PRAGMA`、`SQLITE_RECURSIVE` 及任何写操作）与 `set_progress_handler` VM 步数上限防止慢查询 DoS。

---

## 4. LangGraph Multi-Agent 状态机与幂等 HITL

### 4.1 状态机流转

```mermaid
stateDiagram-v2
    [*] --> supervisor
    supervisor --> log_analyst : "收集日志与错误码分布"
    supervisor --> metric_diagnostician : "探活 + 只读慢SQL/发布漂移"
    supervisor --> runbook_retriever : "查询 Runbook 与复盘依据"
    supervisor --> remediation_planner : "汇总根因与修复动作风险分级"
    supervisor --> approval_gate : "HIGH 风险变更触发 HITL"
    supervisor --> finalize : "只读诊断完成或熔断收口"

    log_analyst --> supervisor
    metric_diagnostician --> supervisor
    runbook_retriever --> supervisor
    remediation_planner --> supervisor
    approval_gate --> finalize : "interrupt() 挂起 -> Command(resume) 恢复"
    finalize --> [*]
```

### 4.2 防失控熔断策略

`supervisor` 在每次调度前检查四类硬性边界，任一触发即置位 `circuit_broken=True` 并直达 `finalize` 输出降级结论：

- 步数上限：`step_count >= max_steps`（默认 `8`）
- 工具调用上限：`tool_call_count >= max_tool_calls`（默认 `10`）
- Token 预算上限：`token_used >= max_token_budget`（默认 `24000`）
- 死循环签名检测：连续重复同一工具与入参签名自动熔断

### 4.3 HITL 持久化挂起与幂等状态机

1. 当 `remediation_planner` 判定修复动作为 `HIGH` 风险（例如网关路由回滚、重启实例、清理缓存）时，`supervisor` 路由至 `approval_gate`。
2. `approval_gate` 先向 `ApprovalStore`（`data/runtime/ops_approvals.db`）写入 `PENDING` 审批单（`execution_count = 0`），再调用 LangGraph 官方 `interrupt(payload)` 挂起图执行，并将完整线程状态持久化至 `SqliteSaver`（`data/runtime/ops_checkpoints.db`）。
3. 运维人员通过 `POST /api/v1/agent/approvals/{approval_id}/decide` 提交 `approve` 或 `reject` 后，`OpsAgentRunner.resume_approval` 以 `Command(resume=...)` 唤醒挂起线程（支持服务重启后跨实例恢复）。
4. 审批状态机采用 SQLite 原子更新，幂等键由 `thread_id | action | target_service | canonical_json(params)` 哈希计算避免跨服务碰撞：
   - 首次 `approve`：`PENDING -> APPROVED -> EXECUTED`，`execution_count` 置为 `1`，`idempotent_replay=False`；
   - 重复 `approve`：命中已 `EXECUTED` 短路保护，直接返回原执行结果，`execution_count` 保持为 `1`，`idempotent_replay=True`，绝不二次执行副作用动作；
   - 不可逆约束：`reject()` 强制校验 `status = 'PENDING'`，禁止将 `APPROVED` 或 `EXECUTED` 审批单逆转为 `REJECTED`；已 `REJECTED` 审批单禁止再次 `approve`（返回 `400` 校验错误）；
   - 挂起线程冲突防护：对处于挂起中断或存在未决 `PENDING` 审批单的 `thread_id` 发起新的 `diagnose` / `stream_diagnose` 时，拒绝覆盖并返回 `409 Conflict`。

---

## 5. 全链路 Trace 可观测性

`src/opsagent/core/tracing.py` 中的 `TraceRecorder` 为每次 RAG 问答与 Agent 排障分配唯一 `trace_id`，并在每个关键阶段（`intent_and_rewrite` / `retrieval` / `rerank` / `refusal_gate` / `mcp:*` / `ops_agent_diagnose` / `ops_agent_resume_approval`）记录起止时间戳、毫秒级耗时、Token 输入输出与状态（`ok` / `degraded` / `interrupted` / `error`），追加落盘至 `data/traces/<trace_id>.jsonl`。前端通过 `GET /api/v1/traces` 与 `GET /api/v1/traces/{trace_id}` 计算 `offset_ms` 与 `end_offset_ms`，渲染甘特瀑布图与 Span 属性详情。
