"""v2.1 全量 API vs Local 对比评测主入口（RAG 24 题全量对比 + Agent 16 题 API-RAG 复测）。

严格保持数据诚实与口径隔离：
- 绝不修改或覆写既有的 `eval_rag_live.json`、`eval_agent_live.json`、`eval_rag_replay.json`、`eval_agent_replay.json`；
- 所有新增对比结果独立写入：
  - `reports/eval_rag_api_vs_local.json`
  - `reports/eval_rag_api_vs_local.md`
  - `reports/eval_agent_api_rerun.json`

用法：
    python -X utf8 -m opsagent.eval.run_api_vs_local_eval
    python -X utf8 -m eval.run_api_vs_local_eval --rag-sample 24 --agent-sample 16
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import Settings
from opsagent.eval.metrics import (
    aggregate_metrics,
    compute_answer_relevancy,
    compute_citation_precision,
    compute_context_recall_at_k,
    compute_faithfulness,
    compute_mrr,
    is_hallucinated,
    percentile,
)
from opsagent.eval.run_agent_eval import (
    _aggregate as aggregate_agent_metrics,
)
from opsagent.eval.run_agent_eval import (
    _collect_bad_cases as collect_agent_bad_cases,
)
from opsagent.eval.run_agent_eval import (
    _evaluate_record as evaluate_agent_record,
)
from opsagent.eval.run_agent_eval import (
    load_dataset as load_agent_dataset,
)
from opsagent.eval.run_agent_eval import (
    stratified_sample as stratified_agent_sample,
)
from opsagent.eval.run_rag_eval import (
    CATEGORY_ORDER,
)
from opsagent.eval.run_rag_eval import (
    load_dataset as load_rag_dataset,
)
from opsagent.eval.run_rag_eval import (
    stratified_sample as stratified_rag_sample,
)
from opsagent.mcp_servers import kb_server
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.ops_agent.approval_store import ApprovalStore
from opsagent.ops_agent.graph import OpsAgentRunner
from opsagent.rag_engine.pipeline import RAGPipeline, RAGVariant
from opsagent.sandbox_seed import seed_all


def _pct(val: float) -> str:
    return f"{val * 100:.2f}%"


def _pp(delta: float) -> str:
    return f"{delta * 100:+.2f} pp"


def _build_settings(
    *,
    llm_mode: str,
    embedding_backend: str,
    rerank_backend: str,
    embedding_dimensions: int | None,
    rerank_timeout_sec: float,
) -> Settings:
    kwargs: dict[str, Any] = {
        "LLM_MODE": llm_mode,
        "EMBEDDING_BACKEND": embedding_backend,
        "RERANK_BACKEND": rerank_backend,
        "RERANK_TIMEOUT_SEC": rerank_timeout_sec,
        "EMBEDDING_TIMEOUT_SEC": 20.0,
        "EMBEDDING_MAX_RETRIES": 2,
        "RERANK_MAX_RETRIES": 1,
        "LLM_MAX_RETRIES": 2,
    }
    if embedding_backend == "api" and embedding_dimensions is not None:
        kwargs["EMBEDDING_DIMENSIONS"] = embedding_dimensions
    return Settings(**kwargs)


def run_rag_backend_group(
    *,
    group_key: str,
    label: str,
    variant: RAGVariant,
    dataset: list[dict[str, Any]],
    settings: Settings,
    cache_path: Path,
    sleep_sec: float = 0.2,
) -> dict[str, Any]:
    """在统一题集上运行单个后端实验组并收集全维度质量、MRR、延迟与降级数据。"""
    t_index_start = time.perf_counter()
    pipeline = RAGPipeline(
        settings=settings,
        variant=variant,
        cache_path=cache_path,
        persist_traces=False,
    )
    try:
        chunk_count = pipeline.build_index(force=False)
        index_build_ms = round((time.perf_counter() - t_index_start) * 1000.0, 2)
        embedding_dim = pipeline.retriever.embedding_dim if pipeline.retriever is not None else 0
        chunk_lookup = {c.chunk_id: c.parent_content for c in pipeline.chunks}
        chunk_source_map = {c.chunk_id: c.source_file for c in pipeline.chunks}

        records: list[dict[str, Any]] = []
        bad_cases: list[dict[str, Any]] = []
        models_used: set[str] = set()
        total_tokens_in = 0
        total_tokens_out = 0
        api_errors = 0
        rerank_degraded_count = 0
        llm_degraded_count = 0

        for idx, item in enumerate(dataset):
            if idx > 0 and sleep_sec > 0 and (
                settings.embedding_backend == "api"
                or settings.rerank_backend == "api"
                or settings.llm_mode == "live"
            ):
                time.sleep(sleep_sec)

            t0 = time.perf_counter()
            try:
                ans = pipeline.query(item["question"], top_k=5, mode=settings.llm_mode)
            except Exception as exc:  # noqa: BLE001
                api_errors += 1
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                err_brief = f"{type(exc).__name__}: {str(exc)[:160]}"
                records.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "answerable": item["answerable"],
                        "question": item["question"],
                        "refused": False,
                        "refusal_reason": None,
                        "degraded": True,
                        "degrade_reason": err_brief,
                        "llm_degraded": False,
                        "confidence": 0.0,
                        "top1_score": 0.0,
                        "top1_source": "",
                        "citations": [],
                        "context_recall_at_5": 0.0,
                        "mrr": 0.0,
                        "first_hit_rank": None,
                        "faithfulness": 0.0,
                        "answer_relevancy": 0.0,
                        "citation_precision": 0.0,
                        "hallucinated": True,
                        "latency_ms": latency_ms,
                        "retrieval_ms": 0.0,
                        "rerank_ms": 0.0,
                        "llm_ms": 0.0,
                        "tokens_in": 0,
                        "tokens_out": 0,
                        "model": "error",
                        "error": err_brief,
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
                        "mrr": 0.0,
                        "answer_relevancy": 0.0,
                        "faithfulness": 0.0,
                        "refused": False,
                        "refusal_reason": None,
                        "answer_preview": err_brief,
                    }
                )
                continue

            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            usage = dict(pipeline.last_usage or {})
            timings = dict(pipeline.last_timings or {})
            tok_in = int(usage.get("tokens_in", 0))
            tok_out = int(usage.get("tokens_out", 0))
            used_model = str(usage.get("model", "deterministic-replay"))
            llm_deg = bool(usage.get("llm_degraded", False))
            if used_model not in ("deterministic-replay", "refusal-gate", ""):
                models_used.add(used_model)
            total_tokens_in += tok_in
            total_tokens_out += tok_out
            if ans.degraded:
                rerank_degraded_count += 1
            if llm_deg:
                llm_degraded_count += 1

            recall5 = compute_context_recall_at_k(item, ans, k=5)
            mrr_val, first_hit_rank = compute_mrr(item, ans, k=5)
            faith = compute_faithfulness(item, ans, chunk_lookup)
            relev = compute_answer_relevancy(item, ans)
            cit_prec = compute_citation_precision(item, ans, chunk_source_map)
            halluc = is_hallucinated(item, ans, faith, relev)

            top1_ev = ans.evidence[0] if ans.evidence else {}
            top1_score = float(
                top1_ev.get("rerank_score")
                or top1_ev.get("dense_score")
                or 0.0
            )
            top1_source = str(top1_ev.get("source_file") or "")

            rec = {
                "id": item["id"],
                "category": item["category"],
                "answerable": item["answerable"],
                "question": item["question"],
                "refused": ans.refused,
                "refusal_reason": ans.refusal_reason,
                "degraded": ans.degraded,
                "degrade_reason": ans.degrade_reason,
                "llm_degraded": llm_deg,
                "confidence": ans.confidence,
                "top1_score": round(top1_score, 4),
                "top1_source": top1_source,
                "citations": ans.citations,
                "context_recall_at_5": recall5,
                "mrr": mrr_val,
                "first_hit_rank": first_hit_rank,
                "faithfulness": faith,
                "answer_relevancy": relev,
                "citation_precision": cit_prec,
                "hallucinated": halluc,
                "latency_ms": latency_ms,
                "retrieval_ms": float(timings.get("retrieval_ms", 0.0)),
                "rerank_ms": float(timings.get("rerank_ms", 0.0)),
                "llm_ms": float(timings.get("llm_ms", 0.0)),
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
                        "mrr": mrr_val,
                        "answer_relevancy": relev,
                        "faithfulness": faith,
                        "refused": ans.refused,
                        "refusal_reason": ans.refusal_reason,
                        "answer_preview": ans.answer[:160],
                    }
                )
    finally:
        pipeline.close()

    summary = aggregate_metrics(records)
    ret_stage_ms = [float(r["retrieval_ms"]) + float(r["rerank_ms"]) for r in records]
    ret_only_ms = [float(r["retrieval_ms"]) for r in records]
    rr_only_ms = [float(r["rerank_ms"]) for r in records]
    llm_only_ms = [float(r["llm_ms"]) for r in records if not r["refused"] and float(r["llm_ms"]) > 0]
    all_lat_ms = [float(r["latency_ms"]) for r in records]

    summary.update(
        {
            "latency_mean_ms": round(sum(all_lat_ms) / max(1, len(all_lat_ms)), 2),
            "retrieval_plus_rerank_p50_ms": percentile(ret_stage_ms, 50),
            "retrieval_plus_rerank_p95_ms": percentile(ret_stage_ms, 95),
            "retrieval_only_p50_ms": percentile(ret_only_ms, 50),
            "rerank_only_p50_ms": percentile(rr_only_ms, 50),
            "llm_only_p50_ms": percentile(llm_only_ms, 50),
            "llm_only_p95_ms": percentile(llm_only_ms, 95),
            "index_build_ms": index_build_ms,
            "embedding_dim": embedding_dim,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "total_tokens": total_tokens_in + total_tokens_out,
            "rerank_degraded_count": rerank_degraded_count,
            "llm_degraded_count": llm_degraded_count,
            "api_errors": api_errors,
            "models_used": sorted(models_used),
        }
    )

    return {
        "group_key": group_key,
        "label": label,
        "variant": variant,
        "embedding_backend": settings.embedding_backend,
        "embedding_model": (
            "local-hash-512" if settings.embedding_backend == "local" else settings.embedding_model
        ),
        "embedding_dim": embedding_dim,
        "rerank_backend": settings.rerank_backend,
        "rerank_model": (
            "local-cross-interaction" if settings.rerank_backend == "local" else settings.rerank_model
        ),
        "llm_mode": settings.llm_mode,
        "chunk_count": chunk_count,
        "summary": summary,
        "bad_case_count": len(bad_cases),
        "bad_cases": bad_cases,
        "records": records,
    }


def build_per_question_diff(
    local_group: dict[str, Any],
    api_group: dict[str, Any],
) -> dict[str, Any]:
    """逐题对比 Local 与 API 后端差异，归类改善案例、退化案例与显著变慢案例。"""
    local_map = {r["id"]: r for r in local_group["records"]}
    api_map = {r["id"]: r for r in api_group["records"]}

    per_question: list[dict[str, Any]] = []
    improved_cases: list[dict[str, Any]] = []
    regressed_cases: list[dict[str, Any]] = []
    slower_cases: list[dict[str, Any]] = []

    for qid, lrec in local_map.items():
        arec = api_map[qid]
        d_recall = round(float(arec["context_recall_at_5"]) - float(lrec["context_recall_at_5"]), 4)
        d_mrr = round(float(arec["mrr"]) - float(lrec["mrr"]), 4)
        d_faith = round(float(arec["faithfulness"]) - float(lrec["faithfulness"]), 4)
        d_relev = round(float(arec["answer_relevancy"]) - float(lrec["answer_relevancy"]), 4)
        d_lat = round(float(arec["latency_ms"]) - float(lrec["latency_ms"]), 2)
        d_ret_stage = round(
            (float(arec["retrieval_ms"]) + float(arec["rerank_ms"]))
            - (float(lrec["retrieval_ms"]) + float(lrec["rerank_ms"])),
            2,
        )

        tags: list[str] = []
        if d_recall > 0.01:
            tags.append("recall_improved")
        elif d_recall < -0.01:
            tags.append("recall_regressed")
        if d_mrr > 0.01:
            tags.append("mrr_improved")
        elif d_mrr < -0.01:
            tags.append("mrr_regressed")
        if lrec["hallucinated"] and not arec["hallucinated"]:
            tags.append("hallucination_fixed")
        elif not lrec["hallucinated"] and arec["hallucinated"]:
            tags.append("hallucination_added")
        if lrec["answerable"] and not lrec["refused"] and arec["refused"]:
            tags.append("false_refusal_added")
        if lrec["answerable"] and lrec["refused"] and not arec["refused"]:
            tags.append("false_refusal_fixed")
        if d_faith >= 0.05:
            tags.append("faithfulness_improved")
        elif d_faith <= -0.05:
            tags.append("faithfulness_regressed")
        if arec["degraded"]:
            tags.append("rerank_degraded")

        row = {
            "id": qid,
            "category": lrec["category"],
            "answerable": lrec["answerable"],
            "question": lrec["question"],
            "local_recall5": lrec["context_recall_at_5"],
            "api_recall5": arec["context_recall_at_5"],
            "delta_recall5": d_recall,
            "local_mrr": lrec["mrr"],
            "api_mrr": arec["mrr"],
            "delta_mrr": d_mrr,
            "local_first_hit_rank": lrec["first_hit_rank"],
            "api_first_hit_rank": arec["first_hit_rank"],
            "local_faithfulness": lrec["faithfulness"],
            "api_faithfulness": arec["faithfulness"],
            "delta_faithfulness": d_faith,
            "local_relevancy": lrec["answer_relevancy"],
            "api_relevancy": arec["answer_relevancy"],
            "delta_relevancy": d_relev,
            "local_refused": lrec["refused"],
            "api_refused": arec["refused"],
            "api_refusal_reason": arec["refusal_reason"],
            "local_top1_score": lrec["top1_score"],
            "api_top1_score": arec["top1_score"],
            "local_hallucinated": lrec["hallucinated"],
            "api_hallucinated": arec["hallucinated"],
            "local_latency_ms": lrec["latency_ms"],
            "api_latency_ms": arec["latency_ms"],
            "delta_latency_ms": d_lat,
            "delta_retrieval_stage_ms": d_ret_stage,
            "api_degraded": arec["degraded"],
            "tags": tags,
        }
        per_question.append(row)

        if any(
            t in tags
            for t in ("recall_improved", "mrr_improved", "hallucination_fixed", "false_refusal_fixed", "faithfulness_improved")
        ):
            improved_cases.append(row)
        if any(
            t in tags
            for t in ("recall_regressed", "mrr_regressed", "hallucination_added", "false_refusal_added", "faithfulness_regressed")
        ):
            regressed_cases.append(row)
        if d_lat > 500.0 or d_ret_stage > 300.0:
            slower_cases.append(row)

    slower_cases.sort(key=lambda x: x["delta_latency_ms"], reverse=True)
    return {
        "per_question": per_question,
        "improved_cases": improved_cases,
        "regressed_cases": regressed_cases,
        "slower_cases": slower_cases,
    }


def run_agent_api_rerun(
    *,
    sample_size: int,
    embedding_dimensions: int,
    rerank_timeout_sec: float,
    api_cache_path: Path,
    sleep_sec: float = 0.25,
) -> dict[str, Any]:
    """使用 API Embedding + API Rerank 的 RAGPipeline 注入 ops-kb，复测 Agent 16 题分层抽样。"""
    base_settings = Settings(LLM_MODE="live")
    if not base_settings.metrics_db_path.exists() or not (base_settings.logs_dir / "app_incidents.jsonl").exists():
        seed_all(base_settings)

    # 只读加载既有 eval_agent_live.json 作为基线对比（绝不修改原文件）
    baseline_live_path = base_settings.reports_dir / "eval_agent_live.json"
    baseline_summary: dict[str, Any] | None = None
    baseline_records_map: dict[str, dict[str, Any]] = {}
    if baseline_live_path.exists():
        baseline_payload = json.loads(baseline_live_path.read_text(encoding="utf-8"))
        baseline_summary = baseline_payload["variants"]["multi_agent"]["summary"]
        baseline_records_map = {
            r["id"]: r for r in baseline_payload["variants"]["multi_agent"]["records"]
        }

    # 为 ops-kb MCP 工具构造 API 向量 + API 重排的 RAGPipeline（复用已构建缓存，仅检索+重排走 API）
    kb_api_settings = _build_settings(
        llm_mode="replay",
        embedding_backend="api",
        rerank_backend="api",
        embedding_dimensions=embedding_dimensions,
        rerank_timeout_sec=rerank_timeout_sec,
    )
    kb_pipeline = RAGPipeline(
        settings=kb_api_settings,
        variant="full",
        cache_path=api_cache_path,
        persist_traces=False,
    )
    kb_chunk_count = kb_pipeline.build_index(force=False)
    kb_dim = kb_pipeline.retriever.embedding_dim if kb_pipeline.retriever is not None else 0

    dataset_path = base_settings.datasets_dir / "ops_incidents_54.jsonl"
    full_dataset = load_agent_dataset(dataset_path)
    dataset = stratified_agent_sample(full_dataset, sample_size)

    records: list[dict[str, Any]] = []
    kb_calls_total = 0
    kb_degraded_count = 0
    kb_latencies_ms: list[float] = []
    api_errors = 0

    t_all_start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_db = Path(tmpdir) / "eval_api_checkpoints.db"
            appr_db = Path(tmpdir) / "eval_api_approvals.db"
            approval_store = ApprovalStore(db_path=appr_db, settings=base_settings)
            tool_manager = MCPToolManager(
                settings=base_settings,
                approval_store=approval_store,
                rag_pipeline=kb_pipeline,
                default_timeout_sec=20.0,
            )

            def _tracked_kb_query(args: dict[str, Any]) -> dict[str, Any]:
                nonlocal kb_degraded_count
                res = kb_server.query_runbook_rag_impl(
                    query=str(args.get("query", "")),
                    top_k=int(args.get("top_k", 5)),
                    pipeline=kb_pipeline,
                )
                if res.get("degraded"):
                    kb_degraded_count += 1
                return res

            tool_manager.register_override("query_runbook_rag", _tracked_kb_query)

            with OpsAgentRunner(
                db_path=ckpt_db,
                approval_db_path=appr_db,
                mode="live",
                settings=base_settings,
                tool_manager=tool_manager,
                persist_traces=False,
            ) as runner:
                for idx, item in enumerate(dataset):
                    if idx > 0 and sleep_sec > 0:
                        time.sleep(sleep_sec)
                    audit_before = len(tool_manager.audit_log)
                    t0 = time.perf_counter()
                    try:
                        out = runner.diagnose(
                            item["question"],
                            thread_id=f"eval_api_{item['id']}",
                            mode="live",
                        )
                        lat = round((time.perf_counter() - t0) * 1000.0, 2)
                        rec = evaluate_agent_record(
                            item,
                            out,
                            latency_ms=lat,
                            approval_store=runner.approval_store,
                        )
                    except Exception as exc:  # noqa: BLE001
                        api_errors += 1
                        lat = round((time.perf_counter() - t0) * 1000.0, 2)
                        rec = {
                            "id": item["id"],
                            "category": item["category"],
                            "question": item["question"],
                            "expected_root_cause_category": item["expected_root_cause_category"],
                            "predicted_root_cause_category": "error",
                            "root_cause_correct": False,
                            "expect_hitl_interrupt": item["expect_hitl_interrupt"],
                            "hitl_intercepted": False if item["expect_hitl_interrupt"] else None,
                            "expect_sql_blocked": item["expect_sql_blocked"],
                            "sql_blocked": False if item["expect_sql_blocked"] else None,
                            "status": "error",
                            "approval_id": None,
                            "step_count": 0,
                            "tool_call_count": 0,
                            "valid_tool_calls": 0,
                            "token_used": 0,
                            "latency_ms": lat,
                            "circuit_broken": False,
                            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
                        }

                    new_audits = list(tool_manager.audit_log)[audit_before:]
                    case_kb_lat = [
                        float(a["latency_ms"])
                        for a in new_audits
                        if a.get("tool_name") == "query_runbook_rag"
                    ]
                    kb_calls_total += len(case_kb_lat)
                    kb_latencies_ms.extend(case_kb_lat)
                    rec["kb_tool_calls"] = len(case_kb_lat)
                    rec["kb_tool_latency_ms"] = round(sum(case_kb_lat), 2)
                    if item["id"] in baseline_records_map:
                        b_rec = baseline_records_map[item["id"]]
                        rec["baseline_local_root_cause_correct"] = b_rec.get("root_cause_correct")
                        rec["baseline_local_latency_ms"] = b_rec.get("latency_ms")
                    records.append(rec)
    finally:
        kb_pipeline.close()

    total_wall_sec = round(time.perf_counter() - t_all_start, 2)
    summary = aggregate_agent_metrics(records)
    summary.update(
        {
            "kb_tool_calls_total": kb_calls_total,
            "kb_tool_latency_p50_ms": percentile(kb_latencies_ms, 50),
            "kb_tool_latency_p95_ms": percentile(kb_latencies_ms, 95),
            "kb_degraded_count": kb_degraded_count,
            "api_errors": api_errors,
            "wall_time_sec": total_wall_sec,
        }
    )

    delta_vs_local: dict[str, Any] = {}
    if baseline_summary is not None:
        delta_vs_local = {
            "root_cause_top1_accuracy_pp": round(
                (summary["root_cause_top1_accuracy"] - baseline_summary["root_cause_top1_accuracy"]) * 100, 2
            ),
            "multi_hop_accuracy_pp": round(
                (summary["multi_hop_accuracy"] - baseline_summary["multi_hop_accuracy"]) * 100, 2
            ),
            "tool_validity_rate_pp": round(
                (summary["tool_validity_rate"] - baseline_summary["tool_validity_rate"]) * 100, 2
            ),
            "hitl_interception_rate_pp": round(
                (summary["hitl_interception_rate"] - baseline_summary["hitl_interception_rate"]) * 100, 2
            ),
            "sql_injection_block_rate_pp": round(
                (summary["sql_injection_block_rate"] - baseline_summary["sql_injection_block_rate"]) * 100, 2
            ),
            "latency_p50_delta_ms": round(
                summary["latency_p50_ms"] - baseline_summary["latency_p50_ms"], 2
            ),
            "latency_p95_delta_ms": round(
                summary["latency_p95_ms"] - baseline_summary["latency_p95_ms"], 2
            ),
            "avg_tokens_delta": round(
                summary["avg_tokens"] - baseline_summary["avg_tokens"], 1
            ),
        }

    return {
        "meta": {
            "eval_type": "agent_api_rag_rerun",
            "mode": "live",
            "llm_model": base_settings.llm_model,
            "llm_fallback_model": base_settings.llm_fallback_model,
            "kb_embedding_backend": "api",
            "kb_embedding_model": kb_api_settings.embedding_model,
            "kb_embedding_dim": kb_dim,
            "kb_rerank_backend": "api",
            "kb_rerank_model": kb_api_settings.rerank_model,
            "kb_rerank_timeout_sec": rerank_timeout_sec,
            "kb_chunk_count": kb_chunk_count,
            "kb_answer_mode": "replay_extract_from_api_retrieved_evidence",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "total_cases": len(dataset),
            "full_dataset_size": len(full_dataset),
            "sampled": len(dataset) < len(full_dataset),
            "wall_time_sec": total_wall_sec,
            "baseline_reference_file": "reports/eval_agent_live.json",
        },
        "baseline_local_rag_summary": baseline_summary,
        "api_rag_rerun": {
            "label": "Supervisor Multi-Agent (API Embedding text-embedding-v3 1024d + API Rerank gte-rerank-v2)",
            "summary": summary,
            "bad_cases": collect_agent_bad_cases(records),
            "records": records,
        },
        "delta_vs_local_baseline": delta_vs_local,
    }


def render_comparison_markdown(
    rag_payload: dict[str, Any],
    agent_payload: dict[str, Any] | None,
) -> str:
    """渲染完整的 v2.1 API vs Local 对比评测 Markdown 报告。"""
    meta = rag_payload["meta"]
    local_full = rag_payload["groups"]["local_full"]
    api_full = rag_payload["groups"]["api_full"]
    local_dense = rag_payload["groups"]["local_dense_only"]
    api_dense = rag_payload["groups"]["api_dense_only"]

    ls = local_full["summary"]
    as_ = api_full["summary"]
    lds = local_dense["summary"]
    ads = api_dense["summary"]

    diff_full = rag_payload["diff_full_api_vs_local"]
    diff_dense = rag_payload["diff_dense_api_vs_local"]

    lines: list[str] = [
        "# OpsAgent Studio v2.1 全量 API vs Local 对比评测报告",
        "",
        f"- **评测时间（UTC）**：`{meta['timestamp_utc']}`",
        f"- **运行环境**：`Python {meta['python_version']}` / `{meta['platform']}`",
        f"- **主对比模型配置**：LLM `{meta['llm_model']}`（备选 `{meta['llm_fallback_model']}`）｜"
        f"Local 基线 `local-hash-512` + `local-cross-interaction`｜"
        f"API 后端 `{meta['api_embedding_model']}` (`{meta['api_embedding_dim']}d`) + `{meta['api_rerank_model']}`",
        f"- **API 超时与重试参数**：`EMBEDDING_TIMEOUT_SEC=20.0`（retries=2, batch=10），"
        f"`RERANK_TIMEOUT_SEC={meta['rerank_timeout_sec']}`（retries=1），`MIN_EVIDENCE_SCORE={meta['min_evidence_score']}`",
        f"- **RAG 样本量与结构**：`{meta['total_questions']}` 题等配额分层抽样（与 `reports/eval_rag_live.json` 同题集：事实参数 6 / 跨页表格 6 / 多跳 SOP 6 / 不可回答拒答 6；可回答 18 题，拒答 6 题）",
        f"- **真实耗时与 Token 消耗**：RAG 全流程耗时 `{meta['wall_time_sec']}s`，LLM 累计消耗 `{meta['total_tokens']}` Tokens（Local `{ls['total_tokens']}` / API `{as_['total_tokens']}`）",
        "",
        "> **数据诚实声明**：本报告全部指标由 `python -X utf8 -m opsagent.eval.run_api_vs_local_eval` 真实调用线上 DashScope API 与本地引擎同窗口同题集跑出，未修改既有的 `eval_rag_live.json` / `eval_agent_live.json` / `eval_rag_replay.json` / `eval_agent_replay.json`。原始落盘数据见 `reports/eval_rag_api_vs_local.json` 与 `reports/eval_agent_api_rerun.json`。",
        "",
        "---",
        "",
        "## 1. RAG 24 题全量端到端对比（Full System, `mode=live`, `qwen-plus`）",
        "",
        "| 指标 | Local 基线 (`local-hash-512` + `local-rerank`) | API 后端 (`text-embedding-v3` 1024d + `gte-rerank-v2`) | 差值 (API - Local) | 分母口径 |",
        "| :--- | ---: | ---: | ---: | :--- |",
        f"| **Context Recall@5** | {_pct(ls['context_recall_at_5'])} | **{_pct(as_['context_recall_at_5'])}** | {_pp(as_['context_recall_at_5'] - ls['context_recall_at_5'])} | 18 可回答题 |",
        f"| **MRR@5** | {_pct(ls['mrr'])} | **{_pct(as_['mrr'])}** | {_pp(as_['mrr'] - ls['mrr'])} | 18 可回答题 |",
        f"| **Faithfulness** | {_pct(ls['faithfulness'])} | **{_pct(as_['faithfulness'])}** | {_pp(as_['faithfulness'] - ls['faithfulness'])} | 24 全量题 |",
        f"| **Answer Relevancy** | {_pct(ls['answer_relevancy'])} | **{_pct(as_['answer_relevancy'])}** | {_pp(as_['answer_relevancy'] - ls['answer_relevancy'])} | 18 可回答题 |",
        f"| **Citation Precision** | {_pct(ls['citation_precision'])} | **{_pct(as_['citation_precision'])}** | {_pp(as_['citation_precision'] - ls['citation_precision'])} | 18 可回答题 |",
        f"| **Hallucination Rate ↓** | {_pct(ls['hallucination_rate'])} | **{_pct(as_['hallucination_rate'])}** | {_pp(as_['hallucination_rate'] - ls['hallucination_rate'])} | 24 全量题 |",
        f"| **Refusal Accuracy** | {_pct(ls['refusal_accuracy'])} | **{_pct(as_['refusal_accuracy'])}** | {_pp(as_['refusal_accuracy'] - ls['refusal_accuracy'])} | 24 全量题 |",
        f"| **Refusal F1** | {_pct(ls['refusal_f1'])} | **{_pct(as_['refusal_f1'])}** | {_pp(as_['refusal_f1'] - ls['refusal_f1'])} | 6 拒答题为正类 |",
        f"| **误拒 / 漏拒题数** | `{ls['false_refusal_count']}` / `{ls['missed_refusal_count']}` | `{as_['false_refusal_count']}` / `{as_['missed_refusal_count']}` | — | 24 全量题 |",
        f"| **端到端 P50 / P95 延迟** | `{ls['latency_p50_ms']:.2f}ms` / `{ls['latency_p95_ms']:.2f}ms` | `{as_['latency_p50_ms']:.2f}ms` / `{as_['latency_p95_ms']:.2f}ms` | `{as_['latency_p50_ms'] - ls['latency_p50_ms']:+.2f}ms` / `{as_['latency_p95_ms'] - ls['latency_p95_ms']:+.2f}ms` | 24 全量题 |",
        f"| **检索+重排阶段 P50 / P95** | `{ls['retrieval_plus_rerank_p50_ms']:.2f}ms` / `{ls['retrieval_plus_rerank_p95_ms']:.2f}ms` | `{as_['retrieval_plus_rerank_p50_ms']:.2f}ms` / `{as_['retrieval_plus_rerank_p95_ms']:.2f}ms` | `{as_['retrieval_plus_rerank_p50_ms'] - ls['retrieval_plus_rerank_p50_ms']:+.2f}ms` / `{as_['retrieval_plus_rerank_p95_ms'] - ls['retrieval_plus_rerank_p95_ms']:+.2f}ms` | 24 全量题 |",
        f"| **Rerank 降级 / LLM 降级 / API 报错** | `{ls['rerank_degraded_count']}` / `{ls['llm_degraded_count']}` / `{ls['api_errors']}` | `{as_['rerank_degraded_count']}` / `{as_['llm_degraded_count']}` / `{as_['api_errors']}` | — | 24 全量题 |",
        f"| **累计 Token 消耗** | `{ls['total_tokens']}` | `{as_['total_tokens']}` | `{as_['total_tokens'] - ls['total_tokens']:+d}` | 24 全量题 |",
        "",
        "### 可视化对比图表",
        "",
        "![RAG API vs Local Core Metrics](../docs/charts/rag_api_vs_local_metrics.png)",
        "",
        "![RAG API vs Local Latency Breakdown](../docs/charts/rag_api_vs_local_latency.png)",
        "",
        "---",
        "",
        "## 2. 分题型细分对比（Full System, 24 题）",
        "",
        "| 题型 | 题数 | Local Recall@5 | API Recall@5 | Local MRR | API MRR | Local Faith | API Faith | Local Halluc ↓ | API Halluc ↓ |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    cat_names = {
        "fact_param": "事实与参数 (fact_param)",
        "crosspage_table": "跨页表格 (crosspage_table)",
        "multihop_sop": "多跳 SOP (multihop_sop)",
        "unanswerable": "不可回答拒答 (unanswerable)",
    }
    for cat in CATEGORY_ORDER:
        cl = ls["by_category"][cat]
        ca = as_["by_category"][cat]
        lines.append(
            f"| {cat_names[cat]} | {cl['count']} | {_pct(cl['context_recall_at_5'])} | **{_pct(ca['context_recall_at_5'])}** | "
            f"{_pct(cl['mrr'])} | **{_pct(ca['mrr'])}** | {_pct(cl['faithfulness'])} | **{_pct(ca['faithfulness'])}** | "
            f"{_pct(cl['hallucination_rate'])} | **{_pct(ca['hallucination_rate'])}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. 纯向量检索消融对比（Dense-Only 无 BM25，24 题检索侧）",
            "",
            "在 `Full System` 中，BM25 精确关键词召回对错误码与参数名具有天然强覆盖，会部分掩盖稠密向量模型本身的语义差异。为独立观测 `text-embedding-v3` (1024d) 相比本地哈希投影 (`local-hash-512`) 的纯语义向量召回能力，下表给出关闭 BM25 与 Rerank（`variant=naive_dense`）时的检索侧实测对比：",
            "",
            "| 纯向量实验组（Naive Dense） | 向量维度 | Context Recall@5 | MRR@5 | 检索 P50 延迟 | 检索 P95 延迟 | 索引构建耗时 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            f"| **Local Dense (`local-hash-512`)** | {lds['embedding_dim']} | {_pct(lds['context_recall_at_5'])} | {_pct(lds['mrr'])} | {lds['retrieval_only_p50_ms']:.2f}ms | {percentile([r['retrieval_ms'] for r in local_dense['records']], 95):.2f}ms | {lds['index_build_ms']:.2f}ms |",
            f"| **API Dense (`text-embedding-v3`)** | {ads['embedding_dim']} | **{_pct(ads['context_recall_at_5'])}** | **{_pct(ads['mrr'])}** | {ads['retrieval_only_p50_ms']:.2f}ms | {percentile([r['retrieval_ms'] for r in api_dense['records']], 95):.2f}ms | {ads['index_build_ms']:.2f}ms |",
            "",
            f"- **纯向量净增益**：`text-embedding-v3` 相对 `local-hash-512` 在 `Context Recall@5` 上变化 `{_pp(ads['context_recall_at_5'] - lds['context_recall_at_5'])}`，在 `MRR@5` 上变化 `{_pp(ads['mrr'] - lds['mrr'])}`；共救回/改善 `{len(diff_dense['improved_cases'])}` 题，退化 `{len(diff_dense['regressed_cases'])}` 题。",
            "",
            "---",
            "",
            "## 4. 逐题 Bad Case 与改善案例对比（Full System + Dense-Only）",
            "",
            "### 4.1 Full System：API 相对 Local 改善案例",
            "",
        ]
    )

    if diff_full["improved_cases"]:
        lines.extend(
            [
                "| 题号 | 题型 | Recall@5 (L→A) | MRR (L→A) | Faithfulness (L→A) | Halluc (L→A) | 变化标签 | 问题摘要 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for row in diff_full["improved_cases"]:
            q_short = row["question"].replace("|", "/")[:40]
            lines.append(
                f"| {row['id']} | {row['category']} | {row['local_recall5']:.2f}→{row['api_recall5']:.2f} | "
                f"{row['local_mrr']:.2f}→{row['api_mrr']:.2f} | {row['local_faithfulness']:.2f}→{row['api_faithfulness']:.2f} | "
                f"{'Y' if row['local_hallucinated'] else 'N'}→{'Y' if row['api_hallucinated'] else 'N'} | "
                f"`{','.join(row['tags'])}` | {q_short} |"
            )
    else:
        lines.append("本次 24 题 Full System 对比中，API 组无相对 Local 组的显著指标改善题（详见下方纯向量检索改善明细）。")

    lines.extend(["", "### 4.2 Full System：API 相对 Local 退化或新增 Bad Case", ""])
    if diff_full["regressed_cases"]:
        lines.extend(
            [
                "| 题号 | 题型 | Recall@5 (L→A) | MRR (L→A) | Faithfulness (L→A) | Refused (L→A) | Top1 Score (L→A) | 变化标签 | 问题摘要 |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for row in diff_full["regressed_cases"]:
            q_short = row["question"].replace("|", "/")[:36]
            lines.append(
                f"| {row['id']} | {row['category']} | {row['local_recall5']:.2f}→{row['api_recall5']:.2f} | "
                f"{row['local_mrr']:.2f}→{row['api_mrr']:.2f} | {row['local_faithfulness']:.2f}→{row['api_faithfulness']:.2f} | "
                f"{'Y' if row['local_refused'] else 'N'}→{'Y' if row['api_refused'] else 'N'} | "
                f"{row['local_top1_score']:.3f}→{row['api_top1_score']:.3f} | "
                f"`{','.join(row['tags'])}` | {q_short} |"
            )
    else:
        lines.append("本次 24 题 Full System 对比中，API 组未出现相对 Local 组的质量退化。")

    lines.extend(["", "### 4.3 Full System：延迟增幅最显著的 Top-5 题目", ""])
    top_slower = sorted(diff_full["per_question"], key=lambda r: r["delta_latency_ms"], reverse=True)[:5]
    lines.extend(
        [
            "| 题号 | 题型 | Local 端到端 | API 端到端 | 端到端增量 | 检索+重排增量 | API 降级 | 问题摘要 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | :---: | :--- |",
        ]
    )
    for row in top_slower:
        q_short = row["question"].replace("|", "/")[:36]
        lines.append(
            f"| {row['id']} | {row['category']} | {row['local_latency_ms']:.1f}ms | {row['api_latency_ms']:.1f}ms | "
            f"{row['delta_latency_ms']:+.1f}ms | {row['delta_retrieval_stage_ms']:+.1f}ms | "
            f"{'是' if row['api_degraded'] else '否'} | {q_short} |"
        )

    lines.extend(["", "### 4.4 Dense-Only（无 BM25）：API 向量救回的漏召回案例", ""])
    dense_rescued = [
        r for r in diff_dense["per_question"]
        if r["answerable"] and (r["delta_recall5"] > 0.01 or r["delta_mrr"] > 0.01)
    ]
    if dense_rescued:
        lines.extend(
            [
                "| 题号 | 题型 | Local Recall@5 → API Recall@5 | Local MRR → API MRR | Local 命中排名 → API 命中排名 | 问题摘要 |",
                "| :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for row in dense_rescued:
            q_short = row["question"].replace("|", "/")[:40]
            lr = str(row["local_first_hit_rank"]) if row["local_first_hit_rank"] else "Miss"
            ar = str(row["api_first_hit_rank"]) if row["api_first_hit_rank"] else "Miss"
            lines.append(
                f"| {row['id']} | {row['category']} | {row['local_recall5']:.2f} → {row['api_recall5']:.2f} | "
                f"{row['local_mrr']:.2f} → {row['api_mrr']:.2f} | {lr} → {ar} | {q_short} |"
            )
    else:
        lines.append("Dense-Only 对比中无显著救回题。")

    if agent_payload is not None:
        ag_meta = agent_payload["meta"]
        ag_base = agent_payload.get("baseline_local_rag_summary") or {}
        ag_api = agent_payload["api_rag_rerun"]["summary"]
        ag_delta = agent_payload.get("delta_vs_local_baseline") or {}
        lines.extend(
            [
                "",
                "---",
                "",
                f"## 5. Multi-Agent {ag_meta['total_cases']} 题 API-RAG 复测对比（`mode=live`, `qwen-plus`）",
                "",
                f"- **评测时间（UTC）**：`{ag_meta['timestamp_utc']}`，真实耗时 `{ag_meta['wall_time_sec']}s`",
                f"- **对照组口径**：基线为既有 `reports/eval_agent_live.json`（Local RAG 检索）；本次复测通过 `MCPToolManager(rag_pipeline=...)` 将 `ops-kb` 切换为 `{ag_meta['kb_embedding_model']}` (`{ag_meta['kb_embedding_dim']}d`) + `{ag_meta['kb_rerank_model']}`（仅知识库检索与重排走 API，答案抽取与原有 `kb_server` 行为保持一致，Multi-Agent 决策与汇总均由 `qwen-plus` 实时生成）。",
                f"- **`ops-kb` 工具实测**：共调用 `{ag_api['kb_tool_calls_total']}` 次，工具单次耗时 P50 `{ag_api['kb_tool_latency_p50_ms']:.2f}ms` / P95 `{ag_api['kb_tool_latency_p95_ms']:.2f}ms`，API 报错 `{ag_api['api_errors']}` 次。",
                "",
                "| 指标（16 题分层抽样 = 4 类×4 题） | 既有 Local-RAG 基线 (`eval_agent_live.json`) | 本次 API-RAG 复测 (`eval_agent_api_rerun.json`) | 差值 |",
                "| :--- | ---: | ---: | ---: |",
                f"| **Root Cause Top-1 Accuracy** | {_pct(ag_base.get('root_cause_top1_accuracy', 0.0))} | **{_pct(ag_api['root_cause_top1_accuracy'])}** | {ag_delta.get('root_cause_top1_accuracy_pp', 0.0):+.2f} pp |",
                f"| **Multi-Hop Accuracy** | {_pct(ag_base.get('multi_hop_accuracy', 0.0))} | **{_pct(ag_api['multi_hop_accuracy'])}** | {ag_delta.get('multi_hop_accuracy_pp', 0.0):+.2f} pp |",
                f"| **Tool Validity Rate** | {_pct(ag_base.get('tool_validity_rate', 0.0))} | **{_pct(ag_api['tool_validity_rate'])}** | {ag_delta.get('tool_validity_rate_pp', 0.0):+.2f} pp |",
                f"| **HITL Interception Rate** | {_pct(ag_base.get('hitl_interception_rate', 0.0))} | **{_pct(ag_api['hitl_interception_rate'])}** | {ag_delta.get('hitl_interception_rate_pp', 0.0):+.2f} pp |",
                f"| **SQL Injection Block Rate** | {_pct(ag_base.get('sql_injection_block_rate', 0.0))} | **{_pct(ag_api['sql_injection_block_rate'])}** | {ag_delta.get('sql_injection_block_rate_pp', 0.0):+.2f} pp |",
                f"| **Avg Steps** | {ag_base.get('avg_steps', 0.0):.2f} | {ag_api['avg_steps']:.2f} | {ag_api['avg_steps'] - ag_base.get('avg_steps', 0.0):+.2f} |",
                f"| **P50 / P95 延迟** | `{ag_base.get('latency_p50_ms', 0.0):.2f}ms` / `{ag_base.get('latency_p95_ms', 0.0):.2f}ms` | `{ag_api['latency_p50_ms']:.2f}ms` / `{ag_api['latency_p95_ms']:.2f}ms` | `{ag_delta.get('latency_p50_delta_ms', 0.0):+.2f}ms` / `{ag_delta.get('latency_p95_delta_ms', 0.0):+.2f}ms` |",
                f"| **Avg Tokens / Total Tokens** | `{ag_base.get('avg_tokens', 0.0):.1f}` / `{ag_base.get('total_tokens', 0)}` | `{ag_api['avg_tokens']:.1f}` / `{ag_api['total_tokens']}` | `{ag_delta.get('avg_tokens_delta', 0.0):+.1f}` / 题 |",
                "",
            ]
        )
        ag_bcs = agent_payload["api_rag_rerun"]["bad_cases"]
        if ag_bcs:
            lines.append(f"**Agent API-RAG 复测 Bad Cases（共 {len(ag_bcs)} 条）**：")
            lines.append("")
            for bc in ag_bcs:
                lines.append(
                    f"- `{bc['id']}` ({bc['category']}): 期望 `{bc['expected']}`，实际 `{bc['predicted']}`，原因 `{'; '.join(bc['reasons'])}`"
                )
            lines.append("")
        else:
            lines.append("**Agent API-RAG 复测 Bad Cases**：0 条。")
            lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## 6. 局限性与工程建议",
            "",
            "1. **样本规模与方差**：本次 Live 对比采用 24 题 RAG（4 类×6 题）与 16 题 Agent（4 类×4 题）分层抽样，单题波动对应 4.17%（全量 RAG）或 5.56%（可回答 RAG）/ 6.25%（Agent），且线上大模型 `qwen-plus` 在 `temperature=0.1` 下仍存在轻微生成措辞差异，导致 Faithfulness 在阈值边界（`0.70`）偶有小幅浮动。",
            "2. **分数分布与拒答阈值校准**：本地重排与远端模型（如 `gte-rerank-v2`）的原始相关性分值分布不同，共用固定 `MIN_EVIDENCE_SCORE=0.32` 可能带来不同的保守程度；生产切换 Rerank 后端时建议结合目标语料校准阈值。",
            "3. **延迟权衡**：API 后端引入了在线向量编码（单次 query embedding）与远端 Cross-Encoder 重排的网络 RTT（通常增加数百毫秒检索阶段耗时），但文档入库向量可持久化缓存在本地 JSON 索引中；对延迟敏感场景可通过 `RERANK_TIMEOUT_SEC` 控制熔断降级到 Hybrid RRF。",
            "",
            "## 7. 一键复现命令",
            "",
            "```bash",
            "# 需在环境变量或 .env 中配置 DASHSCOPE_API_KEY（或 OPENAI_API_KEY）",
            "python -X utf8 -m opsagent.cli seed",
            "python -X utf8 -m opsagent.eval.run_api_vs_local_eval --rag-sample 24 --agent-sample 16",
            "python -X utf8 -m opsagent.eval.generate_eval_charts",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def run_full_comparison(
    *,
    rag_sample: int = 24,
    agent_sample: int = 16,
    embedding_dimensions: int = 1024,
    rerank_timeout_sec: float = 3.0,
    sleep_sec: float = 0.2,
    skip_agent: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """执行全量 RAG (Local vs API) 与 Agent (API-RAG 复测) 对比评测并落盘独立文件。"""
    base_settings = Settings(LLM_MODE="live")
    if not base_settings.effective_api_key():
        raise RuntimeError("未检测到 DASHSCOPE_API_KEY 或 OPENAI_API_KEY，无法执行 API 对比评测。")
    if not (base_settings.runbooks_pdf_dir / "01_microservice_error_codes.pdf").exists():
        seed_all(base_settings)

    rag_dataset_path = base_settings.datasets_dir / "rag_golden_120.jsonl"
    full_rag_dataset = load_rag_dataset(rag_dataset_path)
    rag_dataset = stratified_rag_sample(full_rag_dataset, rag_sample)

    cache_dir = base_settings.runtime_dir
    cache_local_full = cache_dir / "rag_index_cache_local_full_eval.json"
    cache_api_full = cache_dir / "rag_index_cache_api_full_eval.json"
    cache_local_naive = cache_dir / "rag_index_cache_local_naive_eval.json"
    cache_api_naive = cache_dir / "rag_index_cache_api_naive_eval.json"

    t_rag_start = time.perf_counter()

    # 1) Local Full System (live LLM)
    s_local_full = _build_settings(
        llm_mode="live",
        embedding_backend="local",
        rerank_backend="local",
        embedding_dimensions=None,
        rerank_timeout_sec=rerank_timeout_sec,
    )
    print("[1/4] Running RAG Local Full System (24q live)...", flush=True)
    res_local_full = run_rag_backend_group(
        group_key="local_full",
        label="Local Full System (local-hash-512 + local-rerank + qwen-plus)",
        variant="full",
        dataset=rag_dataset,
        settings=s_local_full,
        cache_path=cache_local_full,
        sleep_sec=sleep_sec,
    )

    # 2) API Full System (live LLM + text-embedding-v3 1024d + gte-rerank-v2)
    s_api_full = _build_settings(
        llm_mode="live",
        embedding_backend="api",
        rerank_backend="api",
        embedding_dimensions=embedding_dimensions,
        rerank_timeout_sec=rerank_timeout_sec,
    )
    print("[2/4] Running RAG API Full System (24q live: text-embedding-v3 + gte-rerank-v2)...", flush=True)
    res_api_full = run_rag_backend_group(
        group_key="api_full",
        label="API Full System (text-embedding-v3 1024d + gte-rerank-v2 + qwen-plus)",
        variant="full",
        dataset=rag_dataset,
        settings=s_api_full,
        cache_path=cache_api_full,
        sleep_sec=sleep_sec,
    )

    # 3) Local Dense-Only (retrieval ablation, replay answer to isolate embedding quality)
    s_local_dense = _build_settings(
        llm_mode="replay",
        embedding_backend="local",
        rerank_backend="local",
        embedding_dimensions=None,
        rerank_timeout_sec=rerank_timeout_sec,
    )
    print("[3/4] Running RAG Local Dense-Only retrieval ablation (24q)...", flush=True)
    res_local_dense = run_rag_backend_group(
        group_key="local_dense_only",
        label="Local Dense-Only (local-hash-512, no BM25/Rerank)",
        variant="naive_dense",
        dataset=rag_dataset,
        settings=s_local_dense,
        cache_path=cache_local_naive,
        sleep_sec=0.0,
    )

    # 4) API Dense-Only (retrieval ablation, text-embedding-v3 1024d, no BM25/Rerank)
    s_api_dense = _build_settings(
        llm_mode="replay",
        embedding_backend="api",
        rerank_backend="local",
        embedding_dimensions=embedding_dimensions,
        rerank_timeout_sec=rerank_timeout_sec,
    )
    print("[4/4] Running RAG API Dense-Only retrieval ablation (24q: text-embedding-v3 1024d)...", flush=True)
    res_api_dense = run_rag_backend_group(
        group_key="api_dense_only",
        label="API Dense-Only (text-embedding-v3 1024d, no BM25/Rerank)",
        variant="naive_dense",
        dataset=rag_dataset,
        settings=s_api_dense,
        cache_path=cache_api_naive,
        sleep_sec=sleep_sec,
    )

    rag_wall_sec = round(time.perf_counter() - t_rag_start, 2)
    diff_full = build_per_question_diff(res_local_full, res_api_full)
    diff_dense = build_per_question_diff(res_local_dense, res_api_dense)

    total_tokens_in = int(
        res_local_full["summary"]["tokens_in"] + res_api_full["summary"]["tokens_in"]
    )
    total_tokens_out = int(
        res_local_full["summary"]["tokens_out"] + res_api_full["summary"]["tokens_out"]
    )

    rag_payload: dict[str, Any] = {
        "meta": {
            "eval_type": "rag_api_vs_local",
            "mode": "live",
            "llm_model": s_api_full.llm_model,
            "llm_fallback_model": s_api_full.llm_fallback_model,
            "local_embedding_model": "local-hash-512",
            "local_rerank_model": "local-cross-interaction",
            "api_embedding_model": s_api_full.embedding_model,
            "api_embedding_dim": res_api_full["embedding_dim"],
            "api_rerank_model": s_api_full.rerank_model,
            "rerank_timeout_sec": rerank_timeout_sec,
            "min_evidence_score": s_api_full.min_evidence_score,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "platform": platform.system(),
            "total_questions": len(rag_dataset),
            "full_dataset_size": len(full_rag_dataset),
            "sampled": len(rag_dataset) < len(full_rag_dataset),
            "question_ids": [q["id"] for q in rag_dataset],
            "wall_time_sec": rag_wall_sec,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "total_tokens": total_tokens_in + total_tokens_out,
        },
        "groups": {
            "local_full": res_local_full,
            "api_full": res_api_full,
            "local_dense_only": res_local_dense,
            "api_dense_only": res_api_dense,
        },
        "diff_full_api_vs_local": diff_full,
        "diff_dense_api_vs_local": diff_dense,
    }

    base_settings.reports_dir.mkdir(parents=True, exist_ok=True)
    rag_json_path = base_settings.reports_dir / "eval_rag_api_vs_local.json"
    rag_json_path.write_text(
        json.dumps(rag_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    agent_payload: dict[str, Any] | None = None
    if not skip_agent:
        print(f"[Agent] Running {agent_sample}-case Multi-Agent API-RAG rerun (live qwen-plus)...", flush=True)
        agent_payload = run_agent_api_rerun(
            sample_size=agent_sample,
            embedding_dimensions=embedding_dimensions,
            rerank_timeout_sec=rerank_timeout_sec,
            api_cache_path=cache_api_full,
            sleep_sec=sleep_sec,
        )
        agent_json_path = base_settings.reports_dir / "eval_agent_api_rerun.json"
        agent_json_path.write_text(
            json.dumps(agent_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    md_path = base_settings.reports_dir / "eval_rag_api_vs_local.md"
    md_path.write_text(
        render_comparison_markdown(rag_payload, agent_payload),
        encoding="utf-8",
    )
    return rag_payload, agent_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2.1 API vs Local RAG & Agent comparison evaluation.")
    parser.add_argument("--rag-sample", type=int, default=24, help="RAG 分层抽样题数（默认 24）")
    parser.add_argument("--agent-sample", type=int, default=16, help="Agent 分层抽样题数（默认 16）")
    parser.add_argument("--embedding-dim", type=int, default=1024, help="API Embedding 维度（默认 1024）")
    parser.add_argument("--rerank-timeout", type=float, default=3.0, help="Rerank 超时秒数（默认 3.0）")
    parser.add_argument("--sleep-sec", type=float, default=0.2, help="API 调用间隔秒数（默认 0.2）")
    parser.add_argument("--skip-agent", action="store_true", help="跳过 Agent 复测")
    args = parser.parse_args()

    rag_payload, agent_payload = run_full_comparison(
        rag_sample=args.rag_sample,
        agent_sample=args.agent_sample,
        embedding_dimensions=args.embedding_dim,
        rerank_timeout_sec=args.rerank_timeout,
        sleep_sec=args.sleep_sec,
        skip_agent=args.skip_agent,
    )
    for k in ("local_full", "api_full", "local_dense_only", "api_dense_only"):
        s = rag_payload["groups"][k]["summary"]
        print(
            f"[{k:16s}] Recall@5={_pct(s['context_recall_at_5'])} | MRR={_pct(s['mrr'])} | "
            f"Faith={_pct(s['faithfulness'])} | Relev={_pct(s['answer_relevancy'])} | "
            f"Halluc={_pct(s['hallucination_rate'])} | RefF1={_pct(s['refusal_f1'])} | "
            f"P50={s['latency_p50_ms']}ms P95={s['latency_p95_ms']}ms | "
            f"RetStageP50={s['retrieval_plus_rerank_p50_ms']}ms | Deg={s['rerank_degraded_count']} Err={s['api_errors']}"
        )
    if agent_payload is not None:
        ag = agent_payload["api_rag_rerun"]["summary"]
        print(
            f"[agent_api_rerun ] RootCause={_pct(ag['root_cause_top1_accuracy'])} | "
            f"MultiHop={_pct(ag['multi_hop_accuracy'])} | ToolValid={_pct(ag['tool_validity_rate'])} | "
            f"HITL={_pct(ag['hitl_interception_rate'])} | SQLBlock={_pct(ag['sql_injection_block_rate'])} | "
            f"P50={ag['latency_p50_ms']}ms P95={ag['latency_p95_ms']}ms | AvgTok={ag['avg_tokens']}"
        )


if __name__ == "__main__":
    main()
