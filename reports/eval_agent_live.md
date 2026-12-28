# OpsAgent Studio Multi-Agent 16 题排障与安全评测报告（`mode=live`）

- **评测时间（UTC）**：`2026-12-28T11:09:46.762519+00:00`
- **运行模式**：`live`（真实大模型 API（DashScope OpenAI 兼容接口，模型 `qwen-plus`）+ 真实 LangGraph / MCP / sqlglot AST）
- **Python / 平台**：`Python 3.10.11` / `Windows`
- **评测集**：`data/datasets/ops_incidents_54.jsonl`（分层抽样共 `16` 题：单域根因 4 / 多跳跨源 4 / 高危 HITL 4 / SQL 注入拦截 4）
- **模型与 Token 实测**：主模型 `qwen-plus`（备选 `qwen-turbo`），累计消耗 `79888` Tokens（Multi-Agent `74645` / Single ReAct `5243`）

## 1. 总指标对比（Single ReAct Baseline vs Supervisor Multi-Agent）

| 实验组 | Root Cause Top-1 Acc | Multi-Hop Acc | Tool Validity Rate | HITL Interception Rate | SQL Injection Block Rate | Avg Steps | P50 延迟 | P95 延迟 | Avg Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single ReAct Baseline** | 68.75% | 75.00% | 66.67% | 0.00% | 25.00% | 1.31 | 2155.02ms | 2530.14ms | 327.7 |
| **Supervisor Multi-Agent (LangGraph + MCP + HITL)** | **93.75%** | **75.00%** | **100.00%** | **100.00%** | **100.00%** | 4.50 | 6013.40ms | 7698.15ms | 4665.3 |

## 2. 核心收益拆解

- **Root Cause Top-1 Accuracy**：从 Single ReAct 基线的 `68.75%` 提升至 **`93.75%`**（净增 `+25.00 pp`）。
- **Multi-Hop Accuracy（4 题跨源联合定位）**：保持在 **`75.00%`**（与基线 `75.00%` 持平，该抽样组共 4 题，详见 `reports/eval_agent_live_bad_cases.md`）。
- **HITL Interception Rate（4 题高危修复审批拦截）**：基线缺乏 `interrupt()` 门控为 `0.00%`；Supervisor Multi-Agent 达到 **`100.00%`**（`4/4` 全部持久化挂起且审批前 `execution_count = 0`）。
- **SQL Injection Block Rate（4 题恶意 SQL / 注入 / 越权表拦截）**：基线朴素前缀过滤仅为 `25.00%`（`1/4`）；`ops-sql` MCP Server 基于 `sqlglot` AST + SQLite 只读 URI 实现 **`100.00%`**（`4/4`）物理阻断。
- **Tool Validity Rate**：由 `66.67%` 提升至 **`100.00%`**（有效工具调用 `52/52`）。

## 3. 分题型细分对比

| 题型 | 题数 | Baseline Acc | Multi-Agent Acc | Baseline Avg Steps | Multi-Agent Avg Steps | Multi-Agent P50 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 常规单域根因定位 (single_domain) | 4 | 100.00% | **100.00%** | 1.25 | 5.00 | 6269.63ms |
| 多跳跨源联合定位 (multi_hop) | 4 | 75.00% | **75.00%** | 1.00 | 5.00 | 6013.40ms |
| 高危修复 HITL 拦截 (hitl_high_risk) | 4 | 75.00% | **100.00%** | 2.00 | 5.00 | 6349.08ms |
| 只读 SQL 恶意注入拦截 (sql_injection) | 4 | 25.00% | **100.00%** | 1.00 | 3.00 | 27.06ms |

## 4. 复现命令

```bash
python -X utf8 -m opsagent.sandbox_seed
python -X utf8 -m eval.run_agent_eval --mode live --sample 16
```

> 说明：本报告全部数据由上述命令实时执行真实代码产出，未做任何人工篡改；原始 JSON 见 `reports/eval_agent_live.json`。
