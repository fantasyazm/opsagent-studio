"""确定性离线 Replay 引擎：严格基于检索上下文进行抽取与 Citation 绑定，并为 M2 Agent 预留推理接口。"""

from __future__ import annotations

import re
from typing import Any

import jieba

from opsagent.core.schemas import RetrievedChunk

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "及", "对", "将", "把", "为", "被",
    "有", "中", "上", "下", "等", "如何", "什么", "多少", "哪些", "怎么", "是否",
    "应该", "需要", "可以", "请问", "一下", "说明", "介绍", "原因", "处理", "排查",
    "步骤", "方法", "问题", "以及", "还是", "时候", "如果", "配置", "参数", "建议",
    "the", "is", "are", "of", "to", "in", "for", "and", "or", "a", "an",
}

TECH_CODE_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]{1,}|ERR[-_][A-Z0-9]+|\b\d{3,4}\b")


def extract_query_terms(text: str) -> list[str]:
    """抽取中英文与运维错误码/参数名关键词。"""
    terms: list[str] = []
    seen: set[str] = set()
    for code in TECH_CODE_RE.findall(text):
        low = code.lower()
        if low not in seen and low not in STOPWORDS:
            seen.add(low)
            terms.append(low)
    for tok in jieba.lcut(text):
        tok_clean = tok.strip().lower()
        if len(tok_clean) < 2 or tok_clean in STOPWORDS:
            continue
        if re.fullmatch(r"[\W_]+", tok_clean):
            continue
        if tok_clean not in seen:
            seen.add(tok_clean)
            terms.append(tok_clean)
    return terms


def _parse_markdown_table(text: str) -> tuple[list[str], list[list[str]]]:
    """从 Markdown 表格块中提取表头与数据行。"""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 2:
        return [], []
    rows: list[list[str]] = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "") for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return [], []
    # 如果表格没有正常表头（例如跨页表格被拆断导致第 2 页首行直接是数据），仍按行返回
    header = rows[0]
    body = rows[1:] if len(rows) > 1 else []
    return header, body


def _score_text_overlap(query_terms: list[str], text: str, codes: list[str]) -> float:
    low = text.lower()
    if not query_terms and not codes:
        return 0.0
    score = 0.0
    for c in codes:
        if c in low:
            score += 3.0
    for term in query_terms:
        if term in low:
            score += 1.0 + min(len(term), 8) * 0.08
    return score


class DeterministicReplayEngine:
    """离线确定性 Replay 生成器：绝不脱离检索到的证据作答。"""

    def generate_rag_draft(
        self,
        query: str,
        retrieved: list[RetrievedChunk],
        *,
        use_parent_context: bool = True,
        max_citations: int = 3,
    ) -> dict[str, Any]:
        """根据检索证据忠实抽取答案并绑定真实 chunk_id 引用。"""
        if not retrieved:
            return {
                "answer": "未在知识库中检索到与该问题相关的运维资料。",
                "citations": [],
                "confidence": 0.0,
            }

        query_terms = extract_query_terms(query)
        codes = [m.lower() for m in TECH_CODE_RE.findall(query)]

        selected_snippets: list[tuple[float, str, str]] = []
        used_chunk_ids: list[str] = []

        for item in retrieved[:5]:
            chunk = item.chunk
            ctx_text = chunk.parent_content if use_parent_context else chunk.content

            if chunk.is_table:
                header, body = _parse_markdown_table(ctx_text)
                if header:
                    # 检测是否存在真实表头（若跨页撕裂缺少表头，首行本身就是数据）
                    looks_like_header = any(
                        kw in " ".join(header)
                        for kw in (
                            "错误码", "参数", "指标", "服务", "级别", "阈值", "建议", "动作",
                            "说明", "含义", "名称", "状态", "根因", "配置", "策略", "场景",
                            "风险等级", "控制维度", "目标", "预算",
                        )
                    )
                    candidate_rows = body if looks_like_header else [header, *body]
                    best_rows: list[tuple[float, list[str]]] = []
                    for row in candidate_rows:
                        row_str = " | ".join(row)
                        sc = _score_text_overlap(query_terms, row_str, codes)
                        if sc > 0:
                            best_rows.append((sc, row))
                    best_rows.sort(key=lambda x: x[0], reverse=True)
                    if best_rows:
                        top_score, _ = best_rows[0]
                        formatted_rows: list[str] = []
                        for _, row in best_rows[:3]:
                            if looks_like_header and len(header) == len(row):
                                pairs = [f"{h}={v}" for h, v in zip(header, row, strict=True) if v]
                                formatted_rows.append("；".join(pairs))
                            else:
                                formatted_rows.append(" | ".join(row))
                        snippet = (
                            f"依据 `{chunk.source_file}`（第 {chunk.page_start}"
                            + (f"-{chunk.page_end}" if chunk.page_end != chunk.page_start else "")
                            + f" 页，{chunk.section}）："
                            + "；".join(formatted_rows)
                        )
                        selected_snippets.append((top_score + item.rerank_score * 2.5, chunk.chunk_id, snippet))
                        continue

            # 非表格正文按句子/列表项精细抽取（跳过纯 Markdown 标题行）
            raw_lines = [
                ln.strip(" -*•\t")
                for ln in re.split(r"[\n。！？]+", ctx_text)
                if len(ln.strip()) >= 8 and not ln.strip().startswith("#")
            ]
            scored_lines: list[tuple[float, int, str]] = []
            for idx_ln, ln in enumerate(raw_lines):
                # 跳过重复的文档路径标题行
                if ln == chunk.section:
                    continue
                sc = _score_text_overlap(query_terms, ln, codes)
                if sc > 0:
                    scored_lines.append((sc, idx_ln, ln))
            scored_lines.sort(key=lambda x: x[0], reverse=True)
            if scored_lines:
                top_score = scored_lines[0][0]
                # 取前 5 条相关实质内容（如果是紧邻要点列表则尽量保留上下文完整性）
                chosen = sorted(scored_lines[:5], key=lambda x: x[1])
                merged_lines = "。".join(ln for _, _, ln in chosen)
                snippet = (
                    f"依据 `{chunk.source_file}`（{chunk.section}）：{merged_lines}。"
                )
                selected_snippets.append((top_score + item.rerank_score * 2.5, chunk.chunk_id, snippet))

        if not selected_snippets:
            # 没有精准句级命中时，仅复述排名第一证据的摘要（供无护栏基线暴露低质量回答）
            first = retrieved[0]
            fallback_text = (first.chunk.parent_content if use_parent_context else first.chunk.content)[:220].strip()
            return {
                "answer": f"参考 `{first.chunk.source_file}` 相关内容：{fallback_text}",
                "citations": [first.chunk.chunk_id],
                "confidence": round(min(max(first.rerank_score or first.dense_score, 0.05), 0.45), 4),
            }

        selected_snippets.sort(key=lambda x: x[0], reverse=True)
        best_snippet_score = selected_snippets[0][0]
        min_keep_score = best_snippet_score * 0.58
        answer_parts: list[str] = []
        seen_text: set[str] = set()
        for sc, cid, snippet in selected_snippets:
            if len(used_chunk_ids) >= max_citations:
                break
            if len(used_chunk_ids) >= 1 and sc < min_keep_score:
                break
            if snippet in seen_text:
                continue
            seen_text.add(snippet)
            if cid not in used_chunk_ids:
                used_chunk_ids.append(cid)
            answer_parts.append(snippet)

        top_evidence_score = max(
            (r.rerank_score if r.rerank_score > 0 else r.dense_score) for r in retrieved[:3]
        )
        confidence = round(min(max(top_evidence_score, 0.1), 0.98), 4)
        return {
            "answer": "\n".join(answer_parts),
            "citations": used_chunk_ids,
            "confidence": confidence,
        }

    def plan_agent_step(self, state: dict[str, Any]) -> dict[str, Any]:
        """为 M2 Multi-Agent 编排预留的离线确定性决策接口。"""
        step_count = int(state.get("step_count", 0))
        completed_nodes = set(state.get("completed_nodes", []))
        for candidate in ("log_analyst", "metric_diagnostician", "runbook_retriever", "remediation_planner"):
            if candidate not in completed_nodes:
                return {
                    "next_node": candidate,
                    "reason": f"replay_schedule_step_{step_count + 1}",
                }
        return {"next_node": "FINISH", "reason": "all_specialists_completed"}
