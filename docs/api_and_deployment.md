# OpsAgent Studio API 契约与本地部署指南

本文档提供 OpsAgent Studio 的完整 REST / SSE 接口说明、CLI 命令速查、环境变量配置以及本地部署与验证步骤。

---

## 1. 本地部署与启动

### 1.1 前置要求

- Python `>= 3.10`
- 推荐在独立虚拟环境 `.venv` 中安装依赖

### 1.2 安装与初始化

**Windows (PowerShell)**：

```powershell
# 1. 创建虚拟环境并安装项目（含测试与 lint 依赖）
python -X utf8 -m venv .venv
.venv\Scripts\python.exe -X utf8 -m pip install --upgrade pip
.venv\Scripts\python.exe -X utf8 -m pip install -e ".[dev]"

# 2. 复制环境变量模板（默认 LLM_MODE=replay，无需 API Key）
Copy-Item .env.example .env

# 3. 幂等初始化沙盒数据与 SQLite 指标库
.venv\Scripts\python.exe -X utf8 -m opsagent.cli seed
```

**Linux / macOS (Bash/Zsh)**：

```bash
# 1. 创建并激活虚拟环境
python3 -X utf8 -m venv .venv
source .venv/bin/activate
python -X utf8 -m pip install --upgrade pip
python -X utf8 -m pip install -e ".[dev]"

# 2. 复制环境变量模板并按需设置环境变量
cp .env.example .env
export OPSAGENT_PROJECT_ROOT="$(pwd)"
# 生产环境建议开启访问令牌与显式 CORS 白名单：
# export OPSAGENT_API_TOKEN="your-strong-random-token"
# export CORS_ALLOW_ORIGINS="https://ops.example.com"

# 3. 幂等初始化沙盒数据与 SQLite 指标库
python -X utf8 -m opsagent.cli seed
```

### 1.3 启动 Web 控制台与 API 服务

```powershell
# Windows (PowerShell)
.venv\Scripts\python.exe -X utf8 -m opsagent.cli serve --port 18080
```

```bash
# Linux / macOS (Bash/Zsh)
python -X utf8 -m opsagent.cli serve --host 127.0.0.1 --port 18080
```

服务启动后：
- Web 控制台：`http://127.0.0.1:18080/`
- OpenAPI 文档：`http://127.0.0.1:18080/docs`
- 健康检查：`http://127.0.0.1:18080/health`

---

## 2. 环境变量说明

所有配置通过 `src/opsagent/config.py`（Pydantic Settings v2）从项目根 `.env` 或进程环境变量加载，支持通过 `OPSAGENT_PROJECT_ROOT` 跨工作目录定位数据与配置目录：

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `OPSAGENT_PROJECT_ROOT` | 自动定位项目根 | 可选项目根目录覆盖，跨 CWD 或非可编辑安装运行时用于定位 `.env`、`data/`、`reports/`、`docs/` |
| `LLM_MODE` | `replay` | 运行模式：`replay`（离线确定性）或 `live`（真实大模型） |
| `OPENAI_API_KEY` | 空 | OpenAI 兼容接口密钥（优先读取） |
| `DASHSCOPE_API_KEY` | 空 | 阿里云百炼密钥（未设 `OPENAI_API_KEY` 时自动兜底使用） |
| `OPENAI_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | OpenAI 兼容 API 基地址 |
| `LLM_MODEL` | `qwen-plus` | 主推理模型名称 |
| `LLM_FALLBACK_MODEL` | `qwen-turbo` | 主模型失败或限流时的自动降级模型 |
| `CORS_ALLOW_ORIGINS` | `http://127.0.0.1:18080,http://localhost:18080,http://127.0.0.1:8000,http://localhost:8000` | 逗号分隔的 CORS 白名单源（禁止通配符 `*`） |
| `OPSAGENT_API_TOKEN` | 空 | 可选访问令牌；留空时本地开发开箱演示，**生产环境建议配置非空强随机令牌** |
| `EMBEDDING_BACKEND` | `local` | 向量后端：支持 `local`（本地确定性哈希投影）或 `api`（OpenAI 兼容 Embeddings REST）；非法值或 `api` 缺少 Key 时显式抛 `ValueError`，禁止静默回退 |
| `EMBEDDING_MODEL` | `text-embedding-v3` | `EMBEDDING_BACKEND=api` 时使用的向量模型名 |
| `EMBEDDING_BASE_URL` | 空（复用 `OPENAI_BASE_URL`） | 可选独立 Embeddings 基地址（自动补全 `/embeddings`） |
| `EMBEDDING_API_KEY` | 空（复用全局 Key） | 可选独立 Embeddings 密钥；缺省时依次读取 `OPENAI_API_KEY` / `DASHSCOPE_API_KEY` |
| `EMBEDDING_DIMENSIONS` | 空 | 可选向量维度期望值；透传并强校验返回维数，若与缓存索引维度不一致则提示重建索引 |
| `EMBEDDING_BATCH_SIZE` | `10` | Embeddings 请求批量分片大小（默认 `10` 兼容 DashScope 单批限制，上限 `2048`） |
| `EMBEDDING_TIMEOUT_SEC` | `20.0` | Embeddings 单次 HTTP 请求超时（秒） |
| `EMBEDDING_MAX_RETRIES` | `2` | Embeddings 遇到超时、`429` 或 `5xx` 时的指数退避重试次数（`401`/`400` 立即失败） |
| `RERANK_BACKEND` | `local` | 重排后端：支持 `local`（本地跨交互重排）或 `api`（通用 `/rerank` 与 DashScope Text Rerank REST）；非法值或 `api` 缺 Key 显式抛 `ValueError` |
| `RERANK_MODEL` | `gte-rerank-v2` | `RERANK_BACKEND=api` 时使用的重排模型名 |
| `RERANK_BASE_URL` | 空（百炼默认 DashScope Rerank 端点） | 可选自定义 Rerank REST 端点（支持 DashScope 原生与 Cohere/Jina/vLLM 标准 `/rerank`） |
| `RERANK_API_KEY` | 空（复用全局 Key） | 可选独立 Rerank 密钥；缺省时依次读取 `OPENAI_API_KEY` / `DASHSCOPE_API_KEY` |
| `RERANK_API_FORMAT` | `auto` | Rerank 请求/响应协议：`auto`（按 URL 自动识别）、`dashscope` 或 `standard` |
| `RERANK_TIMEOUT_SEC` | `1.5` | 重排超时阈值（秒），超时或上游不可用时自动优雅降级回退 Hybrid RRF |
| `RERANK_MAX_RETRIES` | `1` | Rerank 遇到超时、`429` 或 `5xx` 时的重试次数 |
| `MIN_EVIDENCE_SCORE` | `0.32` | 拒答门控最低证据置信度阈值 |
| `MAX_CONTEXT_CHARS` | `4000` | RAG 与多轮上下文最大字符预算 |
| `MAX_AGENT_STEPS` | `8` | Multi-Agent 单次运行最大步数上限 |
| `MAX_TOOL_CALLS` | `10` | Multi-Agent 单次运行最大 MCP 工具调用上限 |
| `MAX_TOKEN_BUDGET` | `24000` | Multi-Agent 单次运行最大 Token 预算 |
| `LANGCHAIN_TRACING_V2` | `false` | 可选 LangSmith 追踪开关（无 Key 时保持关闭） |

### 2.1 生产安全鉴权开启方式

当配置了非空环境变量 `OPSAGENT_API_TOKEN` 后，以下受保护请求必须携带 `Authorization: Bearer <token>` 或 `X-API-Token: <token>`，否则返回 `401 Unauthorized`：

- `POST /api/v1/agent/approvals/{approval_id}/decide`（高危审批恢复与执行）
- `POST /api/v1/rag/ingest`（重建/刷新知识库索引）
- 任意以 `mode=live` 发起的请求（`/api/v1/rag/query`、`/api/v1/rag/query/stream`、`/api/v1/agent/diagnose`、`/api/v1/agent/diagnose/stream`）

> 安全说明：
> 1. `/health` 接口仅返回布尔状态与模型名（如 `live_available: true`、`llm_model: "qwen-plus"`），不暴露任何密钥文本。
> 2. SSE 流式接口的 `error` 事件统一输出脱敏错误码（`INTERNAL_ERROR` / `UPSTREAM_ERROR` / `UPSTREAM_TIMEOUT` / `THREAD_CONFLICT`）与错误类型，不透传服务端文件路径、SQL 或底层 SDK 原始报错文本。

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
| `POST` | `/api/v1/rag/query` | `question`, `mode`, `variant`, `top_k` (`1-12`), `simulate_rerank_timeout`, `history`（最多 20 条，单条内容不超过 2000 字符） | 同步返回完整 `RAGAnswer`（含 `answer`、`citations`、`evidence`、`refused`、`degraded`、`confidence`、`trace_id`） |
| `POST` | `/api/v1/rag/query/stream` | 同 `/api/v1/rag/query` | 返回 `text/event-stream`，按序推送：`intent` -> `retrieval` -> `rerank` -> `token`/`answer` -> `citation` -> `done`（异常时推送脱敏 `error`） |

### 3.3 Multi-Agent 与 HITL 审批接口（`/api/v1/agent`）

| 方法 | 路径 | 请求体 / 查询参数 | 响应说明 |
| :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/agent/diagnose` | `query`, `thread_id`, `mode`, `max_steps`, `max_tool_calls`, `max_token_budget` | 同步排障；触发高危操作时返回 `status="interrupted"` 及 `approval_id` / `approval_request`；复用仍处于挂起/未决审批状态的 `thread_id` 返回 `409 Conflict` |
| `POST` | `/api/v1/agent/diagnose/stream` | 同 `/api/v1/agent/diagnose` | 返回 `text/event-stream`，实时推送：`node_start` / `tool_call` / `node_end` / `hitl_interrupt` / `trace` / `done`；复用挂起 `thread_id` 返回 `409 Conflict` |
| `POST` | `/api/v1/agent/approvals/{approval_id}/decide` | `thread_id`, `decision` (`approve`/`reject`), `operator`, `comment` | 恢复挂起 LangGraph 线程执行或中止；重复 `approve` 返回 `idempotent_replay=true` 且 `execution_count=1` |
| `GET` | `/api/v1/agent/approvals` | `status`（可选：`PENDING`/`EXECUTED`/`REJECTED`）, `limit` | 查询 HITL 审批历史队列 |
| `GET` | `/api/v1/agent/threads/{thread_id}` | 路径参数 `thread_id` | 查询 `SqliteSaver` 中持久化线程快照、中断载荷与关联审批单 |

### 3.4 评测与 Trace 只读回放接口（`/api/v1`）

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/api/v1/eval/reports` | 读取 `reports/` 下已落盘的 `rag_replay`、`agent_replay`、`rag_live`、`agent_live` 评测汇总 JSON |
| `GET` | `/api/v1/traces` | 只读列出 `data/traces/` 直接子级的合法 `.json`/`.jsonl` Trace 摘要（支持 `limit`、`status`、`q` 筛选，内置脱敏示例 Trace 供开箱预览） |
| `GET` | `/api/v1/traces/{trace_id}` | 只读返回指定 Trace 的完整脱敏详情（严格正则校验 + 路径穿越/软链防护 + 敏感键与本机路径脱敏），包含瀑布图 `offset_ms`/`depth`、结构化 `tool_calls` 输入输出摘要与 `evidence_snippets` 引用来源片段 |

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
# Windows (PowerShell)
.venv\Scripts\python.exe -X utf8 -m ruff check .
.venv\Scripts\python.exe -X utf8 -m pytest -v
```

```bash
# Linux / macOS (Bash/Zsh)
python -X utf8 -m ruff check .
python -X utf8 -m pytest -v
```
