# OpsAgent Studio RAG 消融评测报告（Replay 120 题全量 & Live 24 题实测）

- **评测时间（UTC）**：`2026-12-28T14:52:18.080796+00:00`
- **运行模式**：`replay`（离线确定性 Replay，零外部 API 依赖）
- **Python / 平台**：`Python 3.10.11` / `Windows`
- **评测集**：`data/datasets/rag_golden_120.jsonl`（全量共 `120` 题：事实参数 35 / 跨页表格 30 / 多跳 SOP 30 / 不可回答拒答 25）

## 1. 三组消融总指标对比

| 实验组 | 分块数 | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal Acc | Refusal F1 | P50 延迟 | P95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: Naive Dense** | 104 | 81.79% | 53.15% | 52.20% | 76.32% | 70.83% | 79.17% | 0.00% | 0.84ms | 1.29ms |
| **Baseline 2: Hybrid BM25+Dense+RRF** | 114 | 99.66% | 69.15% | 93.21% | 86.67% | 26.67% | 79.17% | 0.00% | 1.67ms | 2.19ms |
| **Full: Hybrid+Rerank+Rewrite+Guardrail** | 114 | 97.58% | 90.39% | 93.74% | 81.93% | 5.00% | 100.00% | 100.00% | 4.04ms | 5.35ms |

## 2. 关键消融收益拆解（Full vs Baseline 1 / Baseline 2）

- **Context Recall@5**：由 Baseline 1 的 `81.79%` 经跨页表格合并与混合 RRF 提升至 `99.66%`，在引入重排与同父块多样性约束后保持在 **`97.58%`**（相对 Baseline 1 净增 `+15.79 pp`）。
- **Answer Relevancy**：由 `52.20%` → `93.21%` → **`93.74%`**。
- **Hallucination Rate（幻觉率）**：由 `70.83%` → `26.67%` 压降至 **`5.00%`**（拒答门控与 Citation 校验显著消除超纲瞎编）。
- **Refusal Accuracy / F1（拒答能力）**：Baseline 1/2 无拒答护栏均为 `0.00%` F1；Full System 达到 **`100.00%` Accuracy / `100.00%` F1**（误拒 `0` 题，漏拒 `0` 题）。

## 3. 分题型细分指标对比

| 题型 | 题数 | B1 Recall@5 | B2 Recall@5 | Full Recall@5 | B1 Relevancy | B2 Relevancy | Full Relevancy | Full Hallucination |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 事实与参数查询 (fact_param) | 35 | 89.63% | 100.00% | **95.29%** | 53.57% | 97.14% | **95.71%** | 2.86% |
| 跨页表格查表 (crosspage_table) | 30 | 62.00% | 100.00% | **100.00%** | 34.29% | 100.00% | **100.00%** | 0.00% |
| 多跳排障与 SOP (multihop_sop) | 30 | 92.44% | 98.92% | **97.83%** | 68.50% | 81.83% | **85.17%** | 16.67% |
| 不可回答拒答 (unanswerable) | 25 | 0.00% | 0.00% | **100.00%** | 0.00% | 0.00% | **100.00%** | 0.00% |

## 4. 复现命令

```bash
python -X utf8 -m opsagent.sandbox_seed
python -X utf8 -m eval.run_rag_eval --mode replay
```

> 说明：本报告全部数据由上述命令实时执行真实代码产出，未做任何人工篡改；原始 JSON 见 `reports/eval_rag_replay.json`。

---

## 5. LIVE 真实大模型分层抽样实测（DashScope，独立于 Replay 离线基准）

- **实测日期（UTC）**：`2026-12-28T11:12:16.180358+00:00`
- **模式与模型**：`mode=live`，主模型 `qwen-plus`（备选 `qwen-turbo`）
- **抽样规模**：按 4 类题型等配额均衡分层抽样共 **`24` 题**（详见 `reports/eval_rag_live.json` 与 `reports/eval_rag_live.md`）
- **真实 Token 消耗**：累计 `119283` Tokens（Prompt `109066` + Completion `10217`）

| 实验组（LIVE 真实大模型） | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal F1 | P50 延迟 | P95 延迟 | Tokens |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: Naive Dense** | 81.97% | 42.04% | 80.09% | 90.28% | 91.67% | 0.00% | 3366.01ms | 6816.48ms | 27001 |
| **Baseline 2: Hybrid BM25+Dense+RRF** | 100.00% | 51.74% | 90.57% | 94.44% | 45.83% | 0.00% | 3412.69ms | 6171.36ms | 49867 |
| **Full: Hybrid+Rerank+Rewrite+Guardrail** | 99.10% | 79.05% | 92.13% | 92.59% | 16.67% | 100.00% | 3402.61ms | 7999.47ms | 42415 |

复现命令：
```bash
python -X utf8 -m eval.run_rag_eval --mode live --sample 24
```
