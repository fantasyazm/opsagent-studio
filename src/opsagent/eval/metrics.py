"""RAG 评测核心指标计算（Context Recall@5 / Faithfulness / Answer Relevancy / Citation Precision / Hallucination Rate / Refusal F1 / Latency）。"""

from __future__ import annotations

import math
import re
from typing import Any

from opsagent.core.schemas import RAGAnswer
from opsagent.rag_engine.retriever import TECH_TOKEN_RE, tokenize_for_bm25


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def compute_context_recall_at_k(
    item: dict[str, Any],
    answer: RAGAnswer,
    *,
    k: int = 5,
) -> float:
    """计算 Context Recall@K：检验 Top-K 证据是否同时命中目标来源文档与关键事实锚点。"""
    if not item.get("answerable", True):
        return 1.0 if answer.refused else 0.0

    evidence = answer.evidence[:k]
    if not evidence:
        return 0.0

    expected_sources = [s.lower() for s in item.get("expected_sources", [])]
    expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]

    ev_sources = {str(e.get("source_file", "")).lower() for e in evidence}
    # 注意：如果是跨页表格题且未做跨页合并，仅有第 2 页原始文本可能缺失表头语义
    ev_text = "\n".join(
        f"{e.get('section', '')} {e.get('excerpt', '')}" for e in evidence
    ).lower()

    source_hit = 1.0 if (not expected_sources or any(s in ev_sources for s in expected_sources)) else 0.0
    if expected_keywords:
        kw_hits = sum(1 for kw in expected_keywords if kw in ev_text)
        kw_ratio = kw_hits / len(expected_keywords)
    else:
        kw_ratio = source_hit

    # 跨页表格题额外检查召回证据中是否保留了跨页表头/合并语义（真实反映跨页撕裂代价）
    crosspage_factor = 1.0
    if item.get("requires_crosspage_table"):
        has_header_or_merge = any(
            bool(e.get("merged_crosspage")) or ("|" in str(e.get("excerpt", "")) and "---" in str(e.get("excerpt", "")))
            for e in evidence
        )
        if not has_header_or_merge:
            crosspage_factor = 0.65

    score = (0.35 * source_hit + 0.65 * kw_ratio) * crosspage_factor
    return round(min(1.0, max(0.0, score)), 4)


def compute_mrr(
    item: dict[str, Any],
    answer: RAGAnswer,
    *,
    k: int = 5,
) -> tuple[float, int | None]:
    """计算 MRR@K（Mean Reciprocal Rank）：返回 (reciprocal_rank, first_hit_rank)。

    口径定义：
    - 不可回答题：正确拒答记 (1.0, None)，漏拒记 (0.0, None)（汇总时主 MRR 仅以可回答题为分母）。
    - 可回答题：遍历 Top-K 证据，首个同时满足「来源命中 expected_sources」且「命中 >=50% expected_keywords（至少 1 个）」的 1-based 排名 r，记 1/r；无命中记 0.0。
    """
    if not item.get("answerable", True):
        return (1.0 if answer.refused else 0.0), None

    evidence = answer.evidence[:k]
    if not evidence:
        return 0.0, None

    expected_sources = [s.lower() for s in item.get("expected_sources", [])]
    expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
    min_kw_hits = max(1, math.ceil(len(expected_keywords) * 0.5)) if expected_keywords else 0

    for rank_idx, ev in enumerate(evidence, start=1):
        src = str(ev.get("source_file", "")).lower()
        source_ok = not expected_sources or src in expected_sources
        if not source_ok:
            continue
        if not expected_keywords:
            return round(1.0 / rank_idx, 4), rank_idx
        ev_text = f"{ev.get('section', '')} {ev.get('excerpt', '')} {ev.get('parent_content', '')}".lower()
        # 优先校验子块（section + excerpt）是否命中，避免同文档非目标行借 parent_content 搭便车
        child_text = f"{ev.get('section', '')} {ev.get('excerpt', '')}".lower()
        child_hits = sum(1 for kw in expected_keywords if kw in child_text)
        if child_hits >= min_kw_hits:
            return round(1.0 / rank_idx, 4), rank_idx
        # 若跨页或多跳子块被切分，回退检查完整父块，但要求命中全部预期关键词的 75% 以上
        parent_hits = sum(1 for kw in expected_keywords if kw in ev_text)
        if parent_hits >= max(1, math.ceil(len(expected_keywords) * 0.75)):
            return round(1.0 / rank_idx, 4), rank_idx

    return 0.0, None


def compute_faithfulness(
    item: dict[str, Any],
    answer: RAGAnswer,
    chunk_lookup: dict[str, str],
) -> float:
    """计算忠实度：回答中的关键声明与技术数值有多少比例能在已引用证据中找到支撑。"""
    if not item.get("answerable", True):
        # 不可回答题：正确拒答视为 100% 忠实，强行编答视为 0 忠实（幻觉）
        return 1.0 if answer.refused else 0.0

    if answer.refused:
        return 0.0

    if not answer.citations:
        return 0.0

    cited_texts = [chunk_lookup.get(cid, "") for cid in answer.citations if cid in chunk_lookup]
    if not cited_texts:
        return 0.0
    evidence_corpus = _norm("\n".join(cited_texts))

    ans_text = answer.answer
    # 校验回答中的技术实体/数值 + 实词是否均来自引用证据
    tech_claims = list(dict.fromkeys(m.lower() for m in TECH_TOKEN_RE.findall(ans_text)))
    lex_claims = list(dict.fromkeys(t for t in tokenize_for_bm25(ans_text) if len(t) >= 2))

    # 排除格式模板词（如依据、页、章节）
    template_words = {"依据", "参考", "相关", "内容", "章节", "说明", "标准", "建议"}
    lex_claims = [t for t in lex_claims if t not in template_words]

    if not tech_claims and not lex_claims:
        return 0.0

    tech_ratio = (
        sum(1 for c in tech_claims if c in evidence_corpus) / len(tech_claims)
        if tech_claims
        else 1.0
    )
    lex_ratio = (
        sum(1 for t in lex_claims if t in evidence_corpus) / len(lex_claims)
        if lex_claims
        else 1.0
    )
    return round(min(1.0, 0.55 * tech_ratio + 0.45 * lex_ratio), 4)


def compute_answer_relevancy(
    item: dict[str, Any],
    answer: RAGAnswer,
) -> float:
    """计算回答相关性：对比 Golden 标准关键词与参考要点覆盖度。"""
    if not item.get("answerable", True):
        return 1.0 if answer.refused else 0.0

    if answer.refused:
        return 0.0

    ans_low = _norm(answer.answer)
    expected_keywords = [kw.lower() for kw in item.get("expected_keywords", [])]
    if not expected_keywords:
        return 0.0

    hits = sum(1 for kw in expected_keywords if kw in ans_low)
    kw_score = hits / len(expected_keywords)

    # 跨页表格题额外检查回答是否包含清晰字段语义（如 "参数=" / "级别=" / "处置" / "推荐"）
    struct_bonus = 1.0
    if item.get("requires_crosspage_table"):
        has_kv = "=" in answer.answer or any(
            h in answer.answer for h in ("标准处置", "生产推荐值", "推荐基线值", "标准配置值", "级别", "触发红线", "应急", "调优")
        )
        if not has_kv:
            struct_bonus = 0.72

    return round(min(1.0, kw_score * struct_bonus), 4)


def compute_citation_precision(
    item: dict[str, Any],
    answer: RAGAnswer,
    chunk_source_map: dict[str, str],
) -> float:
    """计算 Citation Precision：引用 ID 合法且指向与题目匹配的真实来源文档的比例。"""
    if not item.get("answerable", True):
        return 1.0 if (answer.refused and len(answer.citations) == 0) else 0.0

    if answer.refused or not answer.citations:
        return 0.0

    expected_sources = {s.lower() for s in item.get("expected_sources", [])}
    valid_and_relevant = 0
    for cid in answer.citations:
        src = chunk_source_map.get(cid, "").lower()
        if not src:
            continue
        if not expected_sources or src in expected_sources:
            valid_and_relevant += 1
    return round(valid_and_relevant / len(answer.citations), 4)


def is_hallucinated(
    item: dict[str, Any],
    answer: RAGAnswer,
    faithfulness: float,
    relevancy: float,
) -> bool:
    """判定单题是否产生幻觉：
    1) 不可回答题未拒答 -> 必然幻觉；
    2) 可回答题未拒答但忠实度 < 0.70 或相关性 < 0.35 -> 幻觉/答非所问。
    """
    if not item.get("answerable", True):
        return not answer.refused
    if answer.refused:
        return False
    return faithfulness < 0.70 or relevancy < 0.35


def stratified_sample_by_category(
    dataset: list[dict[str, Any]],
    sample_size: int | None,
    category_order: tuple[str, ...],
) -> list[dict[str, Any]]:
    """按指定类别顺序执行确定性等步长分层抽样，确保样本结构均衡且可复现。"""
    if sample_size is None or sample_size <= 0 or sample_size >= len(dataset):
        return list(dataset)

    buckets: dict[str, list[dict[str, Any]]] = {cat: [] for cat in category_order}
    for item in dataset:
        buckets.setdefault(str(item.get("category", "other")), []).append(item)

    present_cats = [c for c in category_order if buckets.get(c)]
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


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 2)


def aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总 120 题评测全量与分题型指标。"""
    n = max(1, len(records))
    answerable_recs = [r for r in records if r["answerable"]]
    unanswerable_recs = [r for r in records if not r["answerable"]]

    # 拒答混淆矩阵（正类 = 应当拒答）
    tp = sum(1 for r in unanswerable_recs if r["refused"])
    fn = sum(1 for r in unanswerable_recs if not r["refused"])
    fp = sum(1 for r in answerable_recs if r["refused"])
    tn = sum(1 for r in answerable_recs if not r["refused"])

    refusal_acc = (tp + tn) / n
    refusal_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    refusal_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    refusal_f1 = (
        2 * refusal_prec * refusal_rec / (refusal_prec + refusal_rec)
        if (refusal_prec + refusal_rec) > 0
        else 0.0
    )

    latencies = [float(r["latency_ms"]) for r in records]
    ans_n = max(1, len(answerable_recs))

    # 分题型指标统计
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({r["category"] for r in records}):
        sub = [r for r in records if r["category"] == cat]
        sn = max(1, len(sub))
        cat_summary: dict[str, Any] = {
            "count": len(sub),
            "context_recall_at_5": round(sum(r["context_recall_at_5"] for r in sub) / sn, 4),
            "faithfulness": round(sum(r["faithfulness"] for r in sub) / sn, 4),
            "answer_relevancy": round(sum(r["answer_relevancy"] for r in sub) / sn, 4),
            "citation_precision": round(sum(r["citation_precision"] for r in sub) / sn, 4),
            "hallucination_rate": round(sum(1 for r in sub if r["hallucinated"]) / sn, 4),
            "refusal_rate": round(sum(1 for r in sub if r["refused"]) / sn, 4),
        }
        if any("mrr" in r for r in sub):
            cat_summary["mrr"] = round(sum(float(r.get("mrr", 0.0)) for r in sub) / sn, 4)
        by_category[cat] = cat_summary

    result: dict[str, Any] = {
        "total_questions": len(records),
        "answerable_count": len(answerable_recs),
        "unanswerable_count": len(unanswerable_recs),
        "context_recall_at_5": round(sum(r["context_recall_at_5"] for r in answerable_recs) / ans_n, 4),
        "faithfulness": round(sum(r["faithfulness"] for r in records) / n, 4),
        "answer_relevancy": round(sum(r["answer_relevancy"] for r in answerable_recs) / ans_n, 4),
        "citation_precision": round(sum(r["citation_precision"] for r in answerable_recs) / ans_n, 4),
        "hallucination_rate": round(sum(1 for r in records if r["hallucinated"]) / n, 4),
        "refusal_accuracy": round(refusal_acc, 4),
        "refusal_precision": round(refusal_prec, 4),
        "refusal_recall": round(refusal_rec, 4),
        "refusal_f1": round(refusal_f1, 4),
        "false_refusal_count": fp,
        "missed_refusal_count": fn,
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "by_category": by_category,
    }
    if any("mrr" in r for r in records):
        result["mrr"] = round(
            sum(float(r.get("mrr", 0.0)) for r in answerable_recs) / ans_n,
            4,
        )
    return result
