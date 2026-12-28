# OpsAgent Studio RAG 24 题消融评测报告（`mode=live`）

- **评测时间（UTC）**：`2026-12-28T11:12:16.180358+00:00`
- **运行模式**：`live`（真实大模型 API（DashScope OpenAI 兼容接口，模型 `qwen-plus`））
- **Python / 平台**：`Python 3.10.11` / `Windows`
- **评测集**：`data/datasets/rag_golden_120.jsonl`（分层抽样共 `24` 题：事实参数 6 / 跨页表格 6 / 多跳 SOP 6 / 不可回答拒答 6）
- **模型与 Token 实测**：主模型 `qwen-plus`（备选 `qwen-turbo`），累计消耗 `119283` Tokens（输入 `109066` / 输出 `10217`）

## 1. 三组消融总指标对比

| 实验组 | 分块数 | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal Acc | Refusal F1 | P50 延迟 | P95 延迟 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline 1: Naive Dense** | 104 | 81.97% | 42.04% | 80.09% | 90.28% | 91.67% | 75.00% | 0.00% | 3366.01ms | 6816.48ms |
| **Baseline 2: Hybrid BM25+Dense+RRF** | 114 | 100.00% | 51.74% | 90.57% | 94.44% | 45.83% | 75.00% | 0.00% | 3412.69ms | 6171.36ms |
| **Full: Hybrid+Rerank+Rewrite+Guardrail** | 114 | 99.10% | 79.05% | 92.13% | 92.59% | 16.67% | 100.00% | 100.00% | 3402.61ms | 7999.47ms |

## 2. 关键消融收益拆解（Full vs Baseline 1 / Baseline 2）

- **Context Recall@5**：由 Baseline 1 的 `81.97%` 经跨页表格合并与混合 RRF 提升至 `100.00%`，在引入重排与同父块多样性约束后保持在 **`99.10%`**（相对 Baseline 1 净增 `+17.13 pp`）。
- **Answer Relevancy**：由 `80.09%` → `90.57%` → **`92.13%`**。
- **Hallucination Rate（幻觉率）**：由 `91.67%` → `45.83%` 压降至 **`16.67%`**（拒答门控与 Citation 校验显著消除超纲瞎编）。
- **Refusal Accuracy / F1（拒答能力）**：Baseline 1/2 无拒答护栏均为 `0.00%` F1；Full System 达到 **`100.00%` Accuracy / `100.00%` F1**（误拒 `0` 题，漏拒 `0` 题）。

## 3. 分题型细分指标对比

| 题型 | 题数 | B1 Recall@5 | B2 Recall@5 | Full Recall@5 | B1 Relevancy | B2 Relevancy | Full Relevancy | Full Hallucination |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 事实与参数查询 (fact_param) | 6 | 92.78% | 100.00% | **100.00%** | 79.17% | 95.83% | **95.83%** | 50.00% |
| 跨页表格查表 (crosspage_table) | 6 | 58.55% | 100.00% | **100.00%** | 84.72% | 85.61% | **90.28%** | 16.67% |
| 多跳排障与 SOP (multihop_sop) | 6 | 94.58% | 100.00% | **97.29%** | 76.39% | 90.28% | **90.28%** | 0.00% |
| 不可回答拒答 (unanswerable) | 6 | 0.00% | 0.00% | **100.00%** | 0.00% | 0.00% | **100.00%** | 0.00% |

## 4. 复现命令

```bash
python -X utf8 -m opsagent.sandbox_seed
python -X utf8 -m eval.run_rag_eval --mode live --sample 24
```

> 说明：本报告全部数据由上述命令实时执行真实代码产出，未做任何人工篡改；原始 JSON 见 `reports/eval_rag_live.json`。
