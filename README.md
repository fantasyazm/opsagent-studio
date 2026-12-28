# OpsAgent Studio

企业级自动化运维排障 Multi-Agent 与混合检索 RAG 工程平台（当前处于 M1 阶段：工程底座、高仿真脱敏沙盒、跨页表格解析与企业级混合 RAG 引擎及 120 题消融评测已落地，M2/M3 将继续扩展 MCP 工具层、LangGraph Multi-Agent 与 Web 控制台）。

## 快速验证（零 API Key 离线 Replay 模式）

```bash
# 1. 幂等生成高仿真脱敏运维沙盒数据（7 份 PDF / 9 份 MD / 5,400 行日志 / SQLite 指标库）
python -X utf8 -m opsagent.sandbox_seed

# 2. 运行 M1 单元测试（跨页表格合并、混合检索、Rerank 降级、滑窗压缩、拒答门控、Citation 校验、SSE 流）
python -X utf8 -m pytest tests/test_pdf_crosspage_table.py tests/test_rag_hybrid_guardrails.py -v

# 3. 运行 120 题 Golden Dataset × 3 组消融对比评测
python -X utf8 -m eval.run_rag_eval --mode replay
```

## 评测报告

- 120 题消融评测报告：[`docs/rag_eval_report.md`](docs/rag_eval_report.md)
- 原始评测结果与 Bad Case 分析：`reports/eval_rag_replay.md`、`reports/eval_rag_replay.json`、`reports/eval_rag_bad_cases.md`

## License

MIT License © 2026 Fantasy (`fantasyazm@outlook.com`)
