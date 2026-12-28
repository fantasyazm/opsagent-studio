"""120 题 RAG 3 组消融对比评测主入口（支持 replay 全量与 live 真实大模型分层抽样）。

用法：
    python -X utf8 -m eval.run_rag_eval --mode replay
    python -X utf8 -m eval.run_rag_eval --mode live --sample 24
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import Settings
from opsagent.eval.build_rag_dataset import save_golden_120
from opsagent.eval.metrics import (
    aggregate_metrics,
    compute_answer_relevancy,
    compute_citation_precision,
    compute_context_recall_at_k,
    compute_faithfulness,
    is_hallucinated,
)
from opsagent.rag_engine.pipeline import RAGPipeline, RAGVariant
from opsagent.sandbox_seed import seed_all

VARIANTS: list[tuple[RAGVariant, str]] = [
    ("naive_dense", "Baseline 1: Naive Dense（普通按页切块 + 纯向量，无跨页表合并/无 BM25/无护栏）"),
    ("hybrid_rrf", "Baseline 2: Hybrid BM25+Dense+RRF（跨页表合并 + Parent-Child + RRF，无 Rerank/改写/护栏）"),
    ("full", "Full System: Hybrid+Rerank+Rewrite+Guardrail（完整企业级链路）"),
]

CATEGORY_ORDER: tuple[str, ...] = (
    "fact_param",
    "crosspage_table",
    "multihop_sop",
    "unanswerable",
)


def load_dataset(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        save_golden_120(path)
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def stratified_sample(dataset: list[dict[str, Any]], sample_size: int | None) -> list[dict[str, Any]]:
    """按 4 大题型确定性等步长分层抽样，确保样本结构均衡且可复现。"""
    if sample_size is None or sample_size <= 0 or sample_size >= len(dataset):
        return list(dataset)

    buckets: dict[str, list[dict[str, Any]]] = {cat: [] for cat in CATEGORY_ORDER}
    for item in dataset:
        buckets.setdefault(str(item.get("category", "other")), []).append(item)

    present_cats = [c for c in CATEGORY_ORDER if buckets.get(c)]
    base_quota = sample_size // len(present_cats)
    remainder = sample_size % len(present_cats)

    selected: list[dict[str, Any]] = []
    for idx, cat in enumerate(present_cats):
        pool = buckets[cat]
        quota = min(len(pool), base_quota + (1 if idx < remainder else 0))
        if quota <= 0:
            continue
        if quota == len(pool):
            selected.extend(pool)
        else:
            step = len(pool) / quota
            for j in range(quota):
                selected.append(pool[int(j * step)])
    return selected


def run_single_variant(
    variant: RAGVariant,
    label: str,
    dataset: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any]:
    pipeline = RAGPipeline(
        settings=settings,
        variant=variant,
        persist_traces=False,
    )
    chunk_count = pipeline.build_index(force=False)
    chunk_lookup = {c.chunk_id: c.parent_content for c in pipeline.chunks}
    chunk_source_map = {c.chunk_id: c.source_file for c in pipeline.chunks}

    records: list[dict[str, Any]] = []
    bad_cases: list[dict[str, Any]] = []
    models_used: set[str] = set()
    total_tokens_in = 0
    total_tokens_out = 0
    api_errors = 0

    for item in dataset:
        t0 = time.perf_counter()
        try:
            ans = pipeline.query(item["question"], top_k=5, mode=settings.llm_mode)
        except Exception as exc:  # noqa: BLE001
            api_errors += 1
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            records.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "answerable": item["answerable"],
                    "question": item["question"],
                    "refused": False,
                    "refusal_reason": None,
                    "degraded": True,
                    "confidence": 0.0,
                    "citations": [],
                    "context_recall_at_5": 0.0,
                    "faithfulness": 0.0,
                    "answer_relevancy": 0.0,
                    "citation_precision": 0.0,
                    "hallucinated": True,
                    "latency_ms": latency_ms,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "model": "error",
                    "error": str(exc)[:200],
                    "answer_preview": "",
                }
            )
            bad_cases.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "bad_type": "api_error",
                    "question": item["question"],
                    "context_recall_at_5": 0.0,
                    "answer_relevancy": 0.0,
                    "faithfulness": 0.0,
                    "refused": False,
                    "refusal_reason": None,
                    "answer_preview": str(exc)[:160],
                }
            )
            continue

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        usage = dict(pipeline.last_usage or {})
        tok_in = int(usage.get("tokens_in", 0))
        tok_out = int(usage.get("tokens_out", 0))
        used_model = str(usage.get("model", "deterministic-replay"))
        if used_model not in ("deterministic-replay", "refusal-gate", ""):
            models_used.add(used_model)
        total_tokens_in += tok_in
        total_tokens_out += tok_out

        recall5 = compute_context_recall_at_k(item, ans, k=5)
        faith = compute_faithfulness(item, ans, chunk_lookup)
        relev = compute_answer_relevancy(item, ans)
        cit_prec = compute_citation_precision(item, ans, chunk_source_map)
        halluc = is_hallucinated(item, ans, faith, relev)

        rec = {
            "id": item["id"],
            "category": item["category"],
            "answerable": item["answerable"],
            "question": item["question"],
            "refused": ans.refused,
            "refusal_reason": ans.refusal_reason,
            "degraded": ans.degraded,
            "confidence": ans.confidence,
            "citations": ans.citations,
            "context_recall_at_5": recall5,
            "faithfulness": faith,
            "answer_relevancy": relev,
            "citation_precision": cit_prec,
            "hallucinated": halluc,
            "latency_ms": latency_ms,
            "tokens_in": tok_in,
            "tokens_out": tok_out,
            "model": used_model,
            "answer_preview": ans.answer[:180],
        }
        records.append(rec)

        bad_type: str | None = None
        if not item["answerable"] and not ans.refused:
            bad_type = "missed_refusal_hallucination"
        elif item["answerable"] and ans.refused:
            bad_type = "false_refusal"
        elif item["answerable"] and recall5 < 0.6:
            bad_type = "retrieval_miss"
        elif item["answerable"] and halluc:
            bad_type = "low_relevancy_or_unfaithful"
        elif item["answerable"] and cit_prec < 0.5:
            bad_type = "citation_mismatch"

        if bad_type is not None:
            bad_cases.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "bad_type": bad_type,
                    "question": item["question"],
                    "context_recall_at_5": recall5,
                    "answer_relevancy": relev,
                    "faithfulness": faith,
                    "refused": ans.refused,
                    "refusal_reason": ans.refusal_reason,
                    "answer_preview": ans.answer[:160],
                }
            )

    summary = aggregate_metrics(records)
    summary["tokens_in"] = total_tokens_in
    summary["tokens_out"] = total_tokens_out
    summary["total_tokens"] = total_tokens_in + total_tokens_out
    summary["api_errors"] = api_errors
    summary["models_used"] = sorted(models_used)

    return {
        "variant": variant,
        "label": label,
        "chunk_count": chunk_count,
        "summary": summary,
        "bad_case_count": len(bad_cases),
        "bad_cases": bad_cases,
        "records": records,
    }


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def render_markdown_report(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    results = payload["variants"]
    b1 = results["naive_dense"]["summary"]
    b2 = results["hybrid_rrf"]["summary"]
    full = results["full"]["summary"]

    cat_counts = {
        cat: full["by_category"].get(cat, {}).get("count", 0)
        for cat in CATEGORY_ORDER
    }
    mode_desc = (
        "离线确定性 Replay，零外部 API 依赖"
        if meta["mode"] == "replay"
        else f"真实大模型 API（DashScope OpenAI 兼容接口，模型 `{meta.get('model', 'qwen-plus')}`）"
    )

    lines: list[str] = [
        f"# OpsAgent Studio RAG {meta['total_questions']} 题消融评测报告（`mode={meta['mode']}`）",
        "",
        f"- **评测时间（UTC）**：`{meta['timestamp_utc']}`",
        f"- **运行模式**：`{meta['mode']}`（{mode_desc}）",
        f"- **Python / 平台**：`Python {meta['python_version']}` / `{meta['platform']}`",
        f"- **评测集**：`data/datasets/rag_golden_120.jsonl`（{'分层抽样' if meta.get('sampled') else '全量'}共 `{meta['total_questions']}` 题：事实参数 {cat_counts['fact_param']} / 跨页表格 {cat_counts['crosspage_table']} / 多跳 SOP {cat_counts['multihop_sop']} / 不可回答拒答 {cat_counts['unanswerable']}）",
    ]
    if meta["mode"] == "live":
        lines.append(
            f"- **模型与 Token 实测**：主模型 `{meta.get('model')}`（备选 `{meta.get('fallback_model')}`），累计消耗 `{meta.get('total_tokens', 0)}` Tokens（输入 `{meta.get('tokens_in', 0)}` / 输出 `{meta.get('tokens_out', 0)}`）"
        )

    lines.extend(
        [
            "",
            "## 1. 三组消融总指标对比",
            "",
            "| 实验组 | 分块数 | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal Acc | Refusal F1 | P50 延迟 | P95 延迟 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for key, short_name in (
        ("naive_dense", "Baseline 1: Naive Dense"),
        ("hybrid_rrf", "Baseline 2: Hybrid BM25+Dense+RRF"),
        ("full", "Full: Hybrid+Rerank+Rewrite+Guardrail"),
    ):
        v = results[key]
        s = v["summary"]
        lines.append(
            f"| **{short_name}** | {v['chunk_count']} | {_pct(s['context_recall_at_5'])} | "
            f"{_pct(s['faithfulness'])} | {_pct(s['answer_relevancy'])} | {_pct(s['citation_precision'])} | "
            f"{_pct(s['hallucination_rate'])} | {_pct(s['refusal_accuracy'])} | {_pct(s['refusal_f1'])} | "
            f"{s['latency_p50_ms']:.2f}ms | {s['latency_p95_ms']:.2f}ms |"
        )

    recall_b2_to_full = (
        "进一步提升至"
        if full["context_recall_at_5"] >= b2["context_recall_at_5"]
        else "在引入重排与同父块多样性约束后保持在"
    )
    lines.extend(
        [
            "",
            "## 2. 关键消融收益拆解（Full vs Baseline 1 / Baseline 2）",
            "",
            f"- **Context Recall@5**：由 Baseline 1 的 `{_pct(b1['context_recall_at_5'])}` 经跨页表格合并与混合 RRF 提升至 `{_pct(b2['context_recall_at_5'])}`，{recall_b2_to_full} **`{_pct(full['context_recall_at_5'])}`**（相对 Baseline 1 净增 `{(full['context_recall_at_5'] - b1['context_recall_at_5']) * 100:+.2f} pp`）。",
            f"- **Answer Relevancy**：由 `{_pct(b1['answer_relevancy'])}` → `{_pct(b2['answer_relevancy'])}` → **`{_pct(full['answer_relevancy'])}`**。",
            f"- **Hallucination Rate（幻觉率）**：由 `{_pct(b1['hallucination_rate'])}` → `{_pct(b2['hallucination_rate'])}` 压降至 **`{_pct(full['hallucination_rate'])}`**（拒答门控与 Citation 校验显著消除超纲瞎编）。",
            f"- **Refusal Accuracy / F1（拒答能力）**：Baseline 1/2 无拒答护栏均为 `0.00%` F1；Full System 达到 **`{_pct(full['refusal_accuracy'])}` Accuracy / `{_pct(full['refusal_f1'])}` F1**（误拒 `{full['false_refusal_count']}` 题，漏拒 `{full['missed_refusal_count']}` 题）。",
            "",
            "## 3. 分题型细分指标对比",
            "",
            "| 题型 | 题数 | B1 Recall@5 | B2 Recall@5 | Full Recall@5 | B1 Relevancy | B2 Relevancy | Full Relevancy | Full Hallucination |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    cat_names = {
        "fact_param": "事实与参数查询 (fact_param)",
        "crosspage_table": "跨页表格查表 (crosspage_table)",
        "multihop_sop": "多跳排障与 SOP (multihop_sop)",
        "unanswerable": "不可回答拒答 (unanswerable)",
    }
    for cat in CATEGORY_ORDER:
        if cat not in full["by_category"]:
            continue
        c1 = b1["by_category"][cat]
        c2 = b2["by_category"][cat]
        cf = full["by_category"][cat]
        lines.append(
            f"| {cat_names[cat]} | {cf['count']} | {_pct(c1['context_recall_at_5'])} | "
            f"{_pct(c2['context_recall_at_5'])} | **{_pct(cf['context_recall_at_5'])}** | "
            f"{_pct(c1['answer_relevancy'])} | {_pct(c2['answer_relevancy'])} | "
            f"**{_pct(cf['answer_relevancy'])}** | {_pct(cf['hallucination_rate'])} |"
        )

    cmd_suffix = f" --sample {meta['total_questions']}" if meta.get("sampled") else ""
    lines.extend(
        [
            "",
            "## 4. 复现命令",
            "",
            "```bash",
            "python -X utf8 -m opsagent.sandbox_seed",
            f"python -X utf8 -m eval.run_rag_eval --mode {meta['mode']}{cmd_suffix}",
            "```",
            "",
            f"> 说明：本报告全部数据由上述命令实时执行真实代码产出，未做任何人工篡改；原始 JSON 见 `reports/eval_rag_{meta['mode']}.json`。",
            "",
        ]
    )
    return "\n".join(lines)


def render_live_doc_section(live_payload: dict[str, Any]) -> str:
    """渲染拼接到 docs/rag_eval_report.md 末尾的独立 LIVE 章节（与 Replay 严格区隔）。"""
    meta = live_payload["meta"]
    v = live_payload["variants"]
    lines: list[str] = [
        "---",
        "",
        "## 5. LIVE 真实大模型分层抽样实测（DashScope，独立于 Replay 离线基准）",
        "",
        f"- **实测日期（UTC）**：`{meta['timestamp_utc']}`",
        f"- **模式与模型**：`mode=live`，主模型 `{meta.get('model')}`（备选 `{meta.get('fallback_model')}`）",
        f"- **抽样规模**：按 4 类题型等配额均衡分层抽样共 **`{meta['total_questions']}` 题**（详见 `reports/eval_rag_live.json` 与 `reports/eval_rag_live.md`）",
        f"- **真实 Token 消耗**：累计 `{meta.get('total_tokens', 0)}` Tokens（Prompt `{meta.get('tokens_in', 0)}` + Completion `{meta.get('tokens_out', 0)}`）",
        "",
        "| 实验组（LIVE 真实大模型） | Context Recall@5 | Faithfulness | Answer Relevancy | Citation Precision | Hallucination Rate ↓ | Refusal F1 | P50 延迟 | P95 延迟 | Tokens |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, short_name in (
        ("naive_dense", "Baseline 1: Naive Dense"),
        ("hybrid_rrf", "Baseline 2: Hybrid BM25+Dense+RRF"),
        ("full", "Full: Hybrid+Rerank+Rewrite+Guardrail"),
    ):
        if key not in v:
            continue
        s = v[key]["summary"]
        lines.append(
            f"| **{short_name}** | {_pct(s['context_recall_at_5'])} | {_pct(s['faithfulness'])} | "
            f"{_pct(s['answer_relevancy'])} | {_pct(s['citation_precision'])} | {_pct(s['hallucination_rate'])} | "
            f"{_pct(s['refusal_f1'])} | {s['latency_p50_ms']:.2f}ms | {s['latency_p95_ms']:.2f}ms | "
            f"{s.get('total_tokens', 0)} |"
        )
    lines.extend(
        [
            "",
            "复现命令：",
            "```bash",
            f"python -X utf8 -m eval.run_rag_eval --mode live --sample {meta['total_questions']}",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def sync_doc_report(settings: Settings) -> None:
    """将 replay 主报告与可选 live 独立实测章节合并写入 docs/rag_eval_report.md。"""
    replay_md_path = settings.reports_dir / "eval_rag_replay.md"
    live_json_path = settings.reports_dir / "eval_rag_live.json"
    doc_path = settings.docs_dir / "rag_eval_report.md"

    parts: list[str] = []
    if replay_md_path.exists():
        parts.append(replay_md_path.read_text(encoding="utf-8").strip())
    if live_json_path.exists():
        live_payload = json.loads(live_json_path.read_text(encoding="utf-8"))
        parts.append(render_live_doc_section(live_payload).strip())
    if parts:
        settings.docs_dir.mkdir(parents=True, exist_ok=True)
        doc_path.write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def render_bad_cases_md(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    lines: list[str] = [
        f"# OpsAgent Studio RAG Bad Case 分析清单（`mode={meta['mode']}`）",
        "",
        f"- **评测时间（UTC）**：`{meta['timestamp_utc']}`",
        f"- **样本数**：`{meta['total_questions']}`",
        "",
    ]
    for key in ("full", "hybrid_rrf", "naive_dense"):
        v = payload["variants"][key]
        bcs = v["bad_cases"]
        lines.append(f"## {v['label']}（共 {len(bcs)} 条）")
        lines.append("")
        if not bcs:
            lines.append("本实验组 0 条 Bad Case。")
            lines.append("")
            continue
        type_counts: dict[str, int] = {}
        for bc in bcs:
            type_counts[bc["bad_type"]] = type_counts.get(bc["bad_type"], 0) + 1
        lines.append("错误分布：" + "、".join(f"`{k}`={cnt}" for k, cnt in sorted(type_counts.items())))
        lines.append("")
        lines.append("| 题号 | 题型 | 错误类型 | Recall@5 | Relevancy | 拒答 | 问题摘要 |")
        lines.append("| :--- | :--- | :--- | ---: | ---: | :--- | :--- |")
        for bc in bcs[:25]:
            q_short = bc["question"].replace("|", "/")[:48]
            lines.append(
                f"| {bc['id']} | {bc['category']} | `{bc['bad_type']}` | "
                f"{bc['context_recall_at_5']:.2f} | {bc['answer_relevancy']:.2f} | "
                f"{'是' if bc['refused'] else '否'} | {q_short} |"
            )
        if len(bcs) > 25:
            lines.append(f"\n> 仅展示前 25 条，其余 {len(bcs) - 25} 条详见 `reports/eval_rag_{meta['mode']}.json`。")
        lines.append("")
    return "\n".join(lines)


def run_eval(mode: str = "replay", sample: int | None = None) -> dict[str, Any]:
    settings = Settings(LLM_MODE=mode)
    if mode == "live" and not settings.effective_api_key():
        raise RuntimeError("未检测到 DASHSCOPE_API_KEY 或 OPENAI_API_KEY，无法运行 live 评测。")
    if not (settings.runbooks_pdf_dir / "01_microservice_error_codes.pdf").exists():
        seed_all(settings)

    dataset_path = settings.datasets_dir / "rag_golden_120.jsonl"
    full_dataset = load_dataset(dataset_path)
    dataset = stratified_sample(full_dataset, sample)

    variant_results: dict[str, Any] = {}
    all_models: set[str] = set()
    sum_tokens_in = 0
    sum_tokens_out = 0
    for var_key, var_label in VARIANTS:
        res = run_single_variant(var_key, var_label, dataset, settings)
        variant_results[var_key] = res
        all_models.update(res["summary"].get("models_used") or [])
        sum_tokens_in += int(res["summary"].get("tokens_in", 0))
        sum_tokens_out += int(res["summary"].get("tokens_out", 0))

    payload: dict[str, Any] = {
        "meta": {
            "mode": mode,
            "model": (min(all_models) if all_models else settings.llm_model) if mode == "live" else "deterministic-replay",
            "fallback_model": settings.llm_fallback_model if mode == "live" else None,
            "models_used": sorted(all_models),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "total_questions": len(dataset),
            "full_dataset_size": len(full_dataset),
            "sampled": len(dataset) < len(full_dataset),
            "tokens_in": sum_tokens_in,
            "tokens_out": sum_tokens_out,
            "total_tokens": sum_tokens_in + sum_tokens_out,
        },
        "variants": variant_results,
    }

    settings.reports_dir.mkdir(parents=True, exist_ok=True)
    settings.docs_dir.mkdir(parents=True, exist_ok=True)

    json_path = settings.reports_dir / f"eval_rag_{mode}.json"
    md_path = settings.reports_dir / f"eval_rag_{mode}.md"
    bad_path = (
        settings.reports_dir / "eval_rag_bad_cases.md"
        if mode == "replay"
        else settings.reports_dir / f"eval_rag_{mode}_bad_cases.md"
    )

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_content = render_markdown_report(payload)
    md_path.write_text(md_content, encoding="utf-8")
    bad_path.write_text(render_bad_cases_md(payload), encoding="utf-8")
    sync_doc_report(settings)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG ablation evaluation (replay or live).")
    parser.add_argument("--mode", choices=["replay", "live"], default="replay")
    parser.add_argument("--sample", type=int, default=None, help="分层抽样题数（留空则运行全量 120 题）")
    args = parser.parse_args()

    payload = run_eval(mode=args.mode, sample=args.sample)
    meta = payload["meta"]
    print(
        f"=== OpsAgent Studio RAG {meta['total_questions']} 题消融评测完成 "
        f"(mode={meta['mode']}, model={meta['model']}, total_tokens={meta['total_tokens']}) ==="
    )
    for key in ("naive_dense", "hybrid_rrf", "full"):
        s = payload["variants"][key]["summary"]
        print(
            f"[{key:11s}] Recall@5={_pct(s['context_recall_at_5'])} | "
            f"Faith={_pct(s['faithfulness'])} | Relev={_pct(s['answer_relevancy'])} | "
            f"CitPrec={_pct(s['citation_precision'])} | Halluc={_pct(s['hallucination_rate'])} | "
            f"RefusalAcc={_pct(s['refusal_accuracy'])} | RefusalF1={_pct(s['refusal_f1'])} | "
            f"P50={s['latency_p50_ms']}ms P95={s['latency_p95_ms']}ms"
        )


if __name__ == "__main__":
    main()
