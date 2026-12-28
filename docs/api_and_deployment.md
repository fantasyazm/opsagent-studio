# OpsAgent Studio API 契约与本地部署指南

本文档提供 OpsAgent Studio 的完整 REST / SSE 接口说明、CLI 命令速查、环境变量配置以及本地部署与验证步骤。

---

## 1. 本地部署与启动

### 1.1 前置要求

- Python `>= 3.10`
- 推荐在独立虚拟环境 `.venv` 中安装依赖

### 1.2 安装与初始化

```powershell
# 1. 创建虚拟环境并安装项目（含测试依赖）
python -X utf8 -m venv .venv
.venv\Scripts\python.exe -X utf8 -m pip install --upgrade pip
.venv\Scripts\python.exe -X utf8 -m pip install -e ".[dev]"

# 2. 复制环境变量模板（默认 LLM_MODE=replay，无需 API Key）
Copy-Item .env.example .env

# 3. 幂等初始化沙盒数据与 SQLite 指标库
.venv\Scripts\python.exe -X utf8 -m opsagent.cli seed
```

### 1.3 启动 Web 控制台与 API 服务

```powershell
# 启动服务（默认监听 127.0.0.1:8000，可通过 --port 自定义）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli serve --port 18080
```

服务启动后：
- Web 控制台：`http://127.0.0.1:18080/`
- OpenAPI 文档：`http://127.0.0.1:18080/docs`
- 健康检查：`http://127.0.0.1:18080/health`

---

## 2. 环境变量说明

所有配置通过 `src/opsagent/config.py`（Pydantic Settings v2）从 `.env` 或进程环境变量加载，路径均基于项目根目录自动解析：

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `LLM_MODE` | `replay` | 运行模式：`replay`（离线确定性）或 `live`（真实大模型） |
| `OPENAI_API_KEY` | 空 | OpenAI 兼容接口密钥（优先读取） |
| `DASHSCOPE_API_KEY` | 空 | 阿里云百炼密钥（未设 `OPENAI_API_KEY` 时自动兜底使用） |
| `OPENAI_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | OpenAI 兼容 API 基地址 |
| `LLM_MODEL` | `qwen-plus` | 主推理模型名称 |
| `LLM_FALLBACK_MODEL` | `qwen-turbo` | 主模型失败或限流时的自动降级模型 |
| `EMBEDDING_BACKEND` | `local` | 向量后端：`local`（离线确定性向量）或 `api` |
| `RERANK_BACKEND` | `local` | 重排后端：`local` 或 `api` |
| `RERANK_TIMEOUT_SEC` | `1.5` | 重排超时阈值（秒），超时自动降级回退 Hybrid RRF |
| `MIN_EVIDENCE_SCORE` | `0.32` | 拒答门控最低证据置信度阈值 |
| `MAX_CONTEXT_CHARS` | `4000` | RAG 与多轮上下文最大字符预算 |
| `MAX_AGENT_STEPS` | `8` | Multi-Agent 单次运行最大步数上限 |
| `MAX_TOOL_CALLS` | `10` | Multi-Agent 单次运行最大 MCP 工具调用上限 |
| `MAX_TOKEN_BUDGET` | `24000` | Multi-Agent 单次运行最大 Token 预算 |
| `LANGCHAIN_TRACING_V2` | `false` | 可选 LangSmith 追踪开关（无 Key 时保持关闭） |

> 安全说明：`/health` 接口仅返回布尔状态与模型名（如 `live_available: true`、`llm_model: "qwen-plus"`），不暴露任何密钥文本。

---

## 3. REST 与 SSE 接口契约

### 3.1 系统与预设接口

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/` | 返回工程风 Web 控制台静态页面 |
| `GET` | `/health` | 健康检查，返回 `status` / `default_mode` / `live_available` / `llm_model` / `rag_ready` / `rag_chunks` / `db_ready` |
| `GET` | `/api/v1/presets` | 返回控制台一键演示用例（4 组 Agent 场景 + 4 组 RAG 场景） |

### 3.2 混合检索 RAG 接口（`/api/v1/rag`）

| 方法 | 路径 | 请求体关键字段 | 响应说明 |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/rag/ingest` | `variant` (`full`/`hybrid_rrf`/`naive_dense`), `force` (`bool`) | 重建/刷新索引，返回 `document_count`、`chunk_count`、`crosspage_table_chunks` |
| `POST` | `/api/v1/rag/query` | `question`, `mode`, `variant`, `top_k` (`1-12`), `simulate_rerank_timeout`, `history` | 同步返回完整 `RAGAnswer`（含 `answer`、`citations`、`evidence`、`refused`、`degraded`、`confidence`、`trace_id`） |
| `POST` | `/api/v1/rag/query/stream` | 同 `/api/v1/rag/query` | 返回 `text/event-stream`，按序推送：`intent` -> `retrieval` -> `rerank` -> `token`/`answer` -> `citation` -> `done`（异常时推送 `error`） |

### 3.3 Multi-Agent 与 HITL 审批接口（`/api/v1/agent`）

| 方法 | 路径 | 请求体 / 查询参数 | 响应说明 |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/agent/diagnose` | `query`, `thread_id`, `mode`, `max_steps`, `max_tool_calls`, `max_token_budget` | 同步排障；触发高危操作时返回 `status="interrupted"` 及 `approval_id` / `approval_request` |
| `POST` | `/api/v1/agent/diagnose/stream` | 同 `/api/v1/agent/diagnose` | 返回 `text/event-stream`，实时推送：`node_start` / `tool_call` / `node_end` / `hitl_interrupt` / `trace` / `done` |
| `POST` | `/api/v1/agent/approvals/{approval_id}/decide` | `thread_id`, `decision` (`approve`/`reject`), `operator`, `comment` | 恢复挂起 LangGraph 线程执行或中止；重复 `approve` 返回 `idempotent_replay=true` 且 `execution_count=1` |
| `GET` | `/api/v1/agent/approvals` | `status`（可选：`PENDING`/`EXECUTED`/`REJECTED`）, `limit` | 查询 HITL 审批历史队列 |
| `GET` | `/api/v1/agent/threads/{thread_id}` | 路径参数 `thread_id` | 查询 `SqliteSaver` 中持久化线程快照、中断载荷与关联审批单 |

### 3.4 评测与 Trace 观测接口（`/api/v1`）

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/v1/eval/reports` | 读取 `reports/` 下已落盘的 `rag_replay`、`agent_replay`、`rag_live`、`agent_live` 评测汇总 JSON |
| `GET` | `/api/v1/traces` | 按修改时间倒序列出最近落盘的 JSONL Trace 摘要（支持 `limit` 参数） |
| `GET` | `/api/v1/traces/{trace_id}` | 返回指定 Trace 的完整 Span 列表，包含瀑布图相对偏移 `offset_ms` 与 `end_offset_ms` |

---

## 4. CLI 命令速查

```powershell
# 查看全部子命令与参数说明
.venv\Scripts\python.exe -X utf8 -m opsagent.cli --help

# 1. 初始化/重建沙盒数据
.venv\Scripts\python.exe -X utf8 -m opsagent.cli seed

# 2. 启动后端服务与 Web 控制台
.venv\Scripts\python.exe -X utf8 -m opsagent.cli serve --host 127.0.0.1 --port 18080

# 3. 终端运行 4 场景端到端演示（默认 replay，可加 --mode live）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli demo --mode replay

# 4. 运行 RAG 消融评测（不加 --sample 跑全量 120 题）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode replay
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-rag --mode live --sample 24

# 5. 运行 Multi-Agent 基准评测（不加 --sample 跑全量 54 题）
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode replay
.venv\Scripts\python.exe -X utf8 -m opsagent.cli eval-agent --mode live --sample 16
```

---

## 5. 测试与代码检查

```powershell
# 运行全量测试套件（跨页解析、混合检索与护栏、MCP SQL 只读、HITL 幂等与熔断、FastAPI SSE E2E）
.venv\Scripts\python.exe -X utf8 -m pytest -v

# 代码静态检查（可选）
.venv\Scripts\python.exe -X utf8 -m ruff check src tests eval
```
