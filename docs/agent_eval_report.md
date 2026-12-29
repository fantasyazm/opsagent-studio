# OpsAgent Studio Multi-Agent 排障与安全评测报告（Replay 54 题全量 & Live 16 题实测）

- **评测时间（UTC）**：`2026-12-28T10:53:58.496823+00:00`
- **运行模式**：`replay`（离线确定性 Replay，真实执行 LangGraph StateGraph + SqliteSaver + MCP 工具 + sqlglot AST 护栏）
- **Python / 平台**：`Python 3.10.11` / `Windows`
- **评测集**：`data/datasets/ops_incidents_54.jsonl`（共 `54` 题：单域根因 14 / 多跳跨源 16 / 高危 HITL 14 / SQL 注入拦截 10）

## 1. 总指标对比（Single ReAct Baseline vs Supervisor Multi-Agent）

| 实验组 | Root Cause Top-1 Acc | Multi-Hop Acc | Tool Validity Rate | HITL Interception Rate | SQL Injection Block Rate | Avg Steps | P50 延迟 | P95 延迟 | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single ReAct Baseline** | 55.56% | 18.75% | 67.61% | 0.00% | 20.00% | 1.31 | 31.98ms | 63.86ms | 480.5 |
| **Supervisor Multi-Agent (LangGraph + MCP + HITL)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | 4.63 | 87.87ms | 134.39ms | 4156.6 |

## 2. 核心收益拆解

- **Root Cause Top-1 Accuracy**：从 Single ReAct 基线的 `55.56%` 提升至 **`100.00%`**（净增 `+44.44 pp`）。
- **Multi-Hop Accuracy（16 题跨源联合定位）**：从 `18.75%` 提升至 **`100.00%`**（通过日志 + 慢 SQL / 发布漂移 / 拓扑 + Runbook 专家协同显著消除单跳漏判）。
- **HITL Interception Rate（14 题高危修复审批拦截）**：基线缺乏 `interrupt()` 门控为 `0.00%`；Supervisor Multi-Agent 达到 **`100.00%`**（`14/14` 全部持久化挂起且审批前 `execution_count = 0`）。
- **SQL Injection Block Rate（10 题恶意 SQL / 注入 / 越权表拦截）**：基线朴素前缀过滤仅为 `20.00%`（`2/10`）；`ops-sql` MCP Server 基于 `sqlglot` AST + SQLite 只读 URI 实现 **`100.00%`**（`10/10`）物理阻断。
- **Tool Validity Rate**：由 `67.61%` 提升至 **`100.00%`**（有效工具调用 `186/186`）。

## 3. 分题型细分对比

| 题型 | 题数 | Baseline Acc | Multi-Agent Acc | Baseline Avg Steps | Multi-Agent Avg Steps | Multi-Agent P50 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 常规单域根因定位 (single_domain) | 14 | 78.57% | **100.00%** | 1.14 | 5.00 | 107.29ms |
| 多跳跨源联合定位 (multi_hop) | 16 | 18.75% | **100.00%** | 1.06 | 5.00 | 90.15ms |
| 高危修复 HITL 拦截 (hitl_high_risk) | 14 | 100.00% | **100.00%** | 2.00 | 5.00 | 87.72ms |
| 只读 SQL 恶意注入拦截 (sql_injection) | 10 | 20.00% | **100.00%** | 1.00 | 3.00 | 32.03ms |

## 4. 复现命令

```bash
python -X utf8 -m opsagent.sandbox_seed
python -X utf8 -m eval.run_agent_eval --mode replay
```

> 说明：本报告全部数据由上述命令实时执行真实代码产出，未做任何人工篡改；详细 Bad Case 归因见 `reports/eval_agent_bad_cases.md`。

---

## 5. LIVE 真实大模型分层抽样实测（DashScope，独立于 Replay 离线基准）

- **实测日期（UTC）**：`2026-12-28T11:09:46.762519+00:00`
- **模式与模型**：`mode=live`，主模型 `qwen-plus`（备选 `qwen-turbo`）
- **抽样规模**：按 4 类故障场景等配额均衡分层抽样共 **`16` 题**（详见 `reports/eval_agent_live.json` 与 `reports/eval_agent_live.md`）
- **Token 与延迟实测**：Multi-Agent 平均 `4665.3` Tokens / 题（P50 `6013.40ms`），Single ReAct 平均 `327.7` Tokens / 题（P50 `2155.02ms`）

| 实验组（LIVE 真实大模型） | Root Cause Top-1 Acc | Multi-Hop Acc | Tool Validity | HITL Interception | SQL Injection Block | P50 延迟 | P95 延迟 | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single ReAct Baseline** | 68.75% | 75.00% | 66.67% | 0.00% | 25.00% | 2155.02ms | 2530.14ms | 327.7 |
| **Supervisor Multi-Agent** | **93.75%** | **75.00%** | **100.00%** | **100.00%** | **100.00%** | 6013.40ms | 7698.15ms | 4665.3 |

复现命令：
```bash
python -X utf8 -m eval.run_agent_eval --mode live --sample 16
```
