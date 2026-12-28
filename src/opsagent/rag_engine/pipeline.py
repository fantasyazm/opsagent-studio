"""RAG 主编排链路：索引缓存、同步查询、消融变体切换与异步 SSE 流式事件生成。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import DocumentChunk, RAGAnswer, RetrievedChunk
from opsagent.core.tracing import TraceRecorder
from opsagent.llm.client import LLMClient
from opsagent.llm.replay import DeterministicReplayEngine
from opsagent.rag_engine.guardrails import (
    classify_intent,
    compress_history,
    rewrite_query,
    should_refuse,
    validate_and_repair_citations,
)
from opsagent.rag_engine.parser import load_corpus
from opsagent.rag_engine.retriever import HybridRetriever

RAGVariant = Literal["naive_dense", "hybrid_rrf", "full"]


class RAGPipeline:
    """企业级混合检索 RAG 编排器，同时支持同步调用与 FastAPI SSE 流式输出。"""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        variant: RAGVariant = "full",
        sandbox_dir: Path | None = None,
        cache_path: Path | None = None,
        persist_traces: bool = True,
        retriever: HybridRetriever | None = None,
        llm_client: LLMClient | None = None,
        replay_engine: DeterministicReplayEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.variant: RAGVariant = variant
        self.sandbox_dir = sandbox_dir or self.settings.sandbox_dir
        self.cache_path = cache_path or (
            self.settings.runtime_dir / f"rag_index_cache_{variant}.json"
        )
        self.persist_traces = persist_traces
        self.llm_client = llm_client or LLMClient(self.settings)
        self.replay_engine = replay_engine or DeterministicReplayEngine()

        self.chunks: list[DocumentChunk] = []
        self.retriever: HybridRetriever | None = retriever
        if retriever is not None:
            self.chunks = list(retriever.chunks)

    def build_index(self, *, force: bool = False) -> int:
        """构建或加载持久化分块索引，返回分块总数。"""
        if not force and self.cache_path.exists():
            try:
                raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                self.chunks = [DocumentChunk.model_validate(item) for item in raw]
                self.retriever = HybridRetriever(self.chunks, settings=self.settings)
                return len(self.chunks)
            except Exception:  # noqa: BLE001
                pass

        parse_mode = "naive" if self.variant == "naive_dense" else "enhanced"
        self.chunks = load_corpus(self.sandbox_dir, mode=parse_mode)
        self.retriever = HybridRetriever(self.chunks, settings=self.settings)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps([c.model_dump() for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return len(self.chunks)

    def ensure_ready(self) -> HybridRetriever:
        if self.retriever is None:
            self.build_index(force=False)
        assert self.retriever is not None
        return self.retriever

    def _build_evidence_payload(self, retrieved: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": r.chunk.chunk_id,
                "parent_id": r.chunk.parent_id,
                "source_file": r.chunk.source_file,
                "page_start": r.chunk.page_start,
                "page_end": r.chunk.page_end,
                "section": r.chunk.section,
                "is_table": r.chunk.is_table,
                "merged_crosspage": bool(r.chunk.metadata.get("merged_crosspage", False)),
                "bm25_score": r.bm25_score,
                "dense_score": r.dense_score,
                "rrf_score": r.rrf_score,
                "rerank_score": r.rerank_score,
                "rank": r.rank,
                "excerpt": r.chunk.content[:680],
            }
            for r in retrieved
        ]

    async def _generate_live_draft(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        history: list[dict[str, str]] | None,
        *,
        use_parent_context: bool = True,
    ) -> dict[str, Any]:
        """在 live 模式下调用 OpenAI/DashScope 兼容接口生成严格 JSON 结构的带引用回答。"""
        context_blocks: list[str] = []
        used_chars = 0
        for r in retrieved[:4]:
            body = r.chunk.parent_content if use_parent_context else r.chunk.content
            block = (
                f"[{r.chunk.chunk_id}] 来源={r.chunk.source_file} "
                f"页码={r.chunk.page_start}-{r.chunk.page_end} 章节={r.chunk.section}\n{body}\n"
            )
            if used_chars + len(block) > self.settings.max_context_chars:
                block = block[: max(200, self.settings.max_context_chars - used_chars)]
            context_blocks.append(block)
            used_chars += len(block)
            if used_chars >= self.settings.max_context_chars:
                break

        compressed = compress_history(history, max_chars=800, max_turns=4)
        hist_text = "\n".join(f"{m['role']}: {m['content']}" for m in compressed["messages"])

        system_prompt = (
            "你是 OpsAgent Studio 的企业级运维知识库问答助手。"
            "严格基于给定证据回答问题，严禁编造文档中不存在的数字、错误码或参数。"
            "必须仅输出 JSON 对象，包含字段：answer (string), citations (string[]，仅填写引用到的 chunk_id), confidence (0到1之间的浮点数)。"
        )
        user_prompt = (
            (f"历史对话:\n{hist_text}\n\n" if hist_text else "")
            + f"用户问题: {question}\n\n"
            + "检索证据:\n"
            + "\n---\n".join(context_blocks)
        )
        resp = await self.llm_client.chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=700,
        )
        raw = resp.content.strip()
        # 兼容模型可能包裹 ```json ... ```
        if raw.startswith("```"):
            raw = raw.strip("`").lstrip("json").strip()
        try:
            parsed = json.loads(raw)
            return {
                "answer": str(parsed.get("answer", "")).strip(),
                "citations": [str(c) for c in parsed.get("citations", [])],
                "confidence": float(parsed.get("confidence", 0.7)),
                "tokens_in": resp.tokens_in,
                "tokens_out": resp.tokens_out,
            }
        except Exception:  # noqa: BLE001
            # 解析失败时回退到第一个真实引用，不抛出未捕获异常
            return {
                "answer": raw,
                "citations": [retrieved[0].chunk.chunk_id] if retrieved else [],
                "confidence": 0.6,
                "tokens_in": resp.tokens_in,
                "tokens_out": resp.tokens_out,
            }

    def query(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        simulate_rerank_timeout: bool = False,
        simulate_rerank_error: bool = False,
        override_draft: dict[str, Any] | None = None,
    ) -> RAGAnswer:
        """同步执行完整 RAG 链路（兼容 3 组消融变体：naive_dense / hybrid_rrf / full）。"""
        retriever = self.ensure_ready()
        tracer = TraceRecorder(settings=self.settings, persist=self.persist_traces)
        use_guardrails = self.variant == "full"
        use_parent = self.variant != "naive_dense"

        with tracer.span("rag_query", "rag_pipeline", {"variant": self.variant, "query": question[:120]}):
            # Step 1: 意图识别与 Query 改写（仅 Full 模式启用改写与多轮滑窗压缩）
            with tracer.span("intent_and_rewrite", "guardrails") as sp_intent:
                intent = classify_intent(question) if use_guardrails else "runbook_lookup"
                hist_info = compress_history(history, max_chars=self.settings.max_context_chars // 3)
                rewritten = rewrite_query(question, hist_info["messages"]) if use_guardrails else question
                sp_intent.attributes.update(
                    {
                        "intent": intent,
                        "rewritten_query": rewritten[:160],
                        "history_dropped_turns": hist_info["dropped_turns"],
                    }
                )

            # Step 2: 召回与融合
            degraded = False
            degrade_reason: str | None = None
            with tracer.span("retrieval", "retriever", {"variant": self.variant}) as sp_ret:
                if self.variant == "naive_dense":
                    retrieved = retriever.search_dense_only(rewritten, top_k=top_k)
                elif self.variant == "hybrid_rrf":
                    retrieved = retriever.search_hybrid(rewritten, top_k=top_k, candidate_k=20)
                else:
                    candidates = retriever.search_hybrid(rewritten, top_k=max(12, top_k * 2), candidate_k=24)
                    sp_ret.attributes["candidate_count"] = len(candidates)
                    with tracer.span("rerank", "retriever") as sp_rr:
                        retrieved, degraded, degrade_reason = retriever.rerank(
                            rewritten,
                            candidates,
                            top_k=top_k,
                            simulate_timeout=simulate_rerank_timeout,
                            simulate_error=simulate_rerank_error,
                        )
                        if degraded:
                            sp_rr.status = "degraded"
                            sp_rr.attributes["degrade_reason"] = degrade_reason
                sp_ret.attributes["returned_count"] = len(retrieved)

            # Step 3: 拒答门控（仅 Full 模式开启防幻觉拒答）
            if use_guardrails:
                with tracer.span("refusal_gate", "guardrails") as sp_ref:
                    refused, refusal_reason = should_refuse(
                        question,
                        intent,
                        retrieved,
                        min_evidence_score=self.settings.min_evidence_score,
                    )
                    sp_ref.attributes["refused"] = refused
                    if refused:
                        sp_ref.attributes["refusal_reason"] = refusal_reason
                        return RAGAnswer(
                            answer=f"抱歉，当前运维知识库中未检索到足够依据回答该问题（{refusal_reason}）。请补充相关运维手册或确认问题范围后再试。",
                            citations=[],
                            confidence=0.0,
                            refused=True,
                            refusal_reason=refusal_reason,
                            intent=intent,
                            rewritten_query=rewritten,
                            degraded=degraded,
                            degrade_reason=degrade_reason,
                            trace_id=tracer.trace_id,
                            mode=self.settings.llm_mode,
                            evidence=self._build_evidence_payload(retrieved[:3]),
                        )

            # Step 4: 答案生成（支持 live / replay 及测试注入 override_draft）
            with tracer.span("generate_answer", "llm") as sp_gen:
                if override_draft is not None:
                    draft = dict(override_draft)
                elif self.settings.is_live_ready():
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        loop = None
                    if loop is None:
                        draft = asyncio.run(
                            self._generate_live_draft(
                                question,
                                retrieved,
                                history,
                                use_parent_context=use_parent,
                            )
                        )
                    else:
                        draft = self.replay_engine.generate_rag_draft(
                            question,
                            retrieved,
                            use_parent_context=use_parent,
                        )
                else:
                    draft = self.replay_engine.generate_rag_draft(
                        question,
                        retrieved,
                        use_parent_context=use_parent,
                    )
                sp_gen.tokens_in = int(draft.get("tokens_in", 0))
                sp_gen.tokens_out = int(draft.get("tokens_out", 0))

            # Step 5: Citation 溯源核验与纠错（仅 Full 模式强制核验修复）
            raw_citations = [str(c) for c in draft.get("citations", [])]
            if use_guardrails:
                with tracer.span("citation_validation", "guardrails") as sp_cit:
                    check = validate_and_repair_citations(raw_citations, retrieved)
                    final_citations = check["citations"]
                    sp_cit.attributes.update(
                        {
                            "repaired": check["repaired"],
                            "invalid_count": len(check["invalid_citations"]),
                        }
                    )
            else:
                final_citations = raw_citations

            return RAGAnswer(
                answer=str(draft.get("answer", "")).strip(),
                citations=final_citations,
                confidence=round(min(1.0, max(0.0, float(draft.get("confidence", 0.0)))), 4),
                refused=False,
                refusal_reason=None,
                intent=intent,
                rewritten_query=rewritten,
                degraded=degraded,
                degrade_reason=degrade_reason,
                trace_id=tracer.trace_id,
                mode=self.settings.llm_mode,
                evidence=self._build_evidence_payload(retrieved),
            )

    async def stream_query(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        simulate_rerank_timeout: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步 SSE 事件生成器，供 M3 FastAPI `/api/v1/rag/query/stream` 直接接入。"""
        retriever = self.ensure_ready()
        tracer = TraceRecorder(settings=self.settings, persist=self.persist_traces)
        use_guardrails = self.variant == "full"
        use_parent = self.variant != "naive_dense"

        intent = classify_intent(question) if use_guardrails else "runbook_lookup"
        hist_info = compress_history(history, max_chars=self.settings.max_context_chars // 3)
        rewritten = rewrite_query(question, hist_info["messages"]) if use_guardrails else question
        yield {
            "event": "intent",
            "data": {
                "intent": intent,
                "rewritten_query": rewritten,
                "history_dropped_turns": hist_info["dropped_turns"],
                "trace_id": tracer.trace_id,
            },
        }

        if self.variant == "naive_dense":
            retrieved = retriever.search_dense_only(rewritten, top_k=top_k)
            degraded, degrade_reason = False, None
        elif self.variant == "hybrid_rrf":
            retrieved = retriever.search_hybrid(rewritten, top_k=top_k, candidate_k=20)
            degraded, degrade_reason = False, None
        else:
            candidates = retriever.search_hybrid(rewritten, top_k=max(12, top_k * 2), candidate_k=24)
            yield {
                "event": "retrieval",
                "data": {"candidate_count": len(candidates), "top_sources": [c.chunk.source_file for c in candidates[:5]]},
            }
            retrieved, degraded, degrade_reason = retriever.rerank(
                rewritten,
                candidates,
                top_k=top_k,
                simulate_timeout=simulate_rerank_timeout,
            )
            yield {
                "event": "rerank",
                "data": {
                    "degraded": degraded,
                    "degrade_reason": degrade_reason,
                    "top_chunks": [r.chunk.chunk_id for r in retrieved],
                },
            }

        if self.variant != "full":
            yield {
                "event": "retrieval",
                "data": {"candidate_count": len(retrieved), "top_sources": [c.chunk.source_file for c in retrieved[:5]]},
            }

        if use_guardrails:
            refused, refusal_reason = should_refuse(
                question,
                intent,
                retrieved,
                min_evidence_score=self.settings.min_evidence_score,
            )
            if refused:
                answer_obj = RAGAnswer(
                    answer=f"抱歉，当前运维知识库中未检索到足够依据回答该问题（{refusal_reason}）。",
                    citations=[],
                    confidence=0.0,
                    refused=True,
                    refusal_reason=refusal_reason,
                    intent=intent,
                    rewritten_query=rewritten,
                    degraded=degraded,
                    degrade_reason=degrade_reason,
                    trace_id=tracer.trace_id,
                    mode=self.settings.llm_mode,
                    evidence=self._build_evidence_payload(retrieved[:3]),
                )
                yield {"event": "answer", "data": {"text": answer_obj.answer, "refused": True}}
                yield {"event": "citation", "data": {"citations": [], "evidence": answer_obj.evidence}}
                yield {"event": "done", "data": answer_obj.model_dump()}
                return

        if self.settings.is_live_ready():
            draft = await self._generate_live_draft(
                question, retrieved, history, use_parent_context=use_parent
            )
        else:
            draft = self.replay_engine.generate_rag_draft(
                question, retrieved, use_parent_context=use_parent
            )

        check = validate_and_repair_citations([str(c) for c in draft.get("citations", [])], retrieved)
        final_citations = check["citations"] if use_guardrails else [str(c) for c in draft.get("citations", [])]
        answer_text = str(draft.get("answer", "")).strip()

        # 按分片推送 token 事件模拟真实流式体验
        step = 32
        for i in range(0, len(answer_text), step):
            yield {"event": "token", "data": {"delta": answer_text[i : i + step]}}
            await asyncio.sleep(0)

        answer_obj = RAGAnswer(
            answer=answer_text,
            citations=final_citations,
            confidence=round(min(1.0, max(0.0, float(draft.get("confidence", 0.0)))), 4),
            refused=False,
            refusal_reason=None,
            intent=intent,
            rewritten_query=rewritten,
            degraded=degraded,
            degrade_reason=degrade_reason,
            trace_id=tracer.trace_id,
            mode=self.settings.llm_mode,
            evidence=self._build_evidence_payload(retrieved),
        )
        yield {"event": "citation", "data": {"citations": final_citations, "evidence": answer_obj.evidence}}
        yield {"event": "done", "data": answer_obj.model_dump()}
