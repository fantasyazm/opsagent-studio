"""RAG 主编排链路：索引缓存、同步查询、消融变体切换与异步 SSE 流式事件生成。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import DocumentChunk, RAGAnswer, RetrievedChunk
from opsagent.core.tracing import TraceRecorder
from opsagent.llm.client import LLMClient
from opsagent.llm.replay import DeterministicReplayEngine
from opsagent.rag_engine.backends import (
    ApiDenseEncoder,
    ApiRerankClient,
    BackendConfigError,
    EmbeddingDimensionError,
    build_dimension_rebuild_hint,
)
from opsagent.rag_engine.guardrails import (
    classify_intent,
    compress_history,
    rewrite_query,
    should_refuse,
    validate_and_repair_citations,
)
from opsagent.rag_engine.parser import load_corpus
from opsagent.rag_engine.retriever import HybridRetriever, LocalDenseEncoder

RAGVariant = Literal["naive_dense", "hybrid_rrf", "full"]


class _LiveRAGDraftSchema(BaseModel):
    """live 模式大模型 RAG 结构化输出强校验 Schema。"""

    answer: str = Field(..., min_length=1)
    citations: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.75, ge=0.0, le=1.0)


def _extract_json_object(raw: str) -> dict[str, Any]:
    """从大模型文本中稳健提取 JSON 对象（兼容 ```json 包裹或前后说明文字）。"""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("未能从模型输出中解析合法 JSON 对象")


class RAGPipeline:
    """企业级混合检索 RAG 编排器，同时支持同步调用与 FastAPI SSE 流式输出。"""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        variant: RAGVariant = "full",
        sandbox_dir: Path | None = None,
        cache_path: Path | None = None,
        traces_dir: Path | None = None,
        persist_traces: bool = True,
        retriever: HybridRetriever | None = None,
        encoder: LocalDenseEncoder | ApiDenseEncoder | None = None,
        rerank_client: ApiRerankClient | None = None,
        llm_client: LLMClient | None = None,
        replay_engine: DeterministicReplayEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.variant: RAGVariant = variant
        self.sandbox_dir = sandbox_dir or self.settings.sandbox_dir
        self.cache_path = cache_path or (
            self.settings.runtime_dir / f"rag_index_cache_{variant}.json"
        )
        self.traces_dir = traces_dir or self.settings.traces_dir
        self.persist_traces = persist_traces
        self.llm_client = llm_client or LLMClient(self.settings)
        self.replay_engine = replay_engine or DeterministicReplayEngine()
        self._custom_encoder = encoder
        self._custom_rerank_client = rerank_client

        self.chunks: list[DocumentChunk] = []
        self.retriever: HybridRetriever | None = retriever
        self.last_usage: dict[str, Any] = {}
        self.last_timings: dict[str, float] = {}
        self.last_index_notice: str | None = None
        if retriever is not None:
            self.chunks = list(retriever.chunks)

    def close(self) -> None:
        """安全回收底层 HybridRetriever 持有的线程池资源。"""
        if self.retriever is not None:
            self.retriever.close()
            self.retriever = None

    def __enter__(self) -> RAGPipeline:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _effective_embedding_model_id(self) -> str:
        if self.settings.embedding_backend == "local":
            return "local-hash-512"
        return self.settings.embedding_model

    def _expected_embedding_dim(self) -> int | None:
        if self._custom_encoder is not None and self._custom_encoder.dim:
            return int(self._custom_encoder.dim)
        if self.settings.embedding_backend == "local":
            return 512
        return self.settings.embedding_dimensions

    def check_cache_compatibility(self) -> tuple[bool, str | None]:
        """检查本地索引缓存与当前 Embedding 后端/模型/维度配置是否兼容，不兼容时返回重建提示。"""
        if not self.cache_path.exists():
            return True, None
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False, "检测到索引缓存文件损坏，请重建索引（build_index(force=True) 或 POST /api/v1/rag/ingest）。"

        cur_backend = self.settings.embedding_backend
        cur_model = self._effective_embedding_model_id()
        cur_dim = self._expected_embedding_dim()

        if isinstance(raw, list):
            if cur_backend == "api":
                return (
                    False,
                    build_dimension_rebuild_hint(
                        expected_dim=cur_dim,
                        actual_dim=None,
                        reason="检测到旧版纯分块缓存未包含 API 向量矩阵（当前 EMBEDDING_BACKEND='api'）",
                    ),
                )
            return True, None

        if not isinstance(raw, dict) or not isinstance(raw.get("chunks"), list):
            return False, "检测到索引缓存格式无效，请重建索引（build_index(force=True)）。"

        meta = raw.get("index_meta") if isinstance(raw.get("index_meta"), dict) else {}
        cached_backend = str(meta.get("embedding_backend", "local"))
        cached_model = str(meta.get("embedding_model", "local-hash-512"))
        cached_dim = meta.get("embedding_dim")
        cached_dim_int = int(cached_dim) if isinstance(cached_dim, int) else None

        if cached_backend != cur_backend or cached_model != cur_model:
            return (
                False,
                build_dimension_rebuild_hint(
                    expected_dim=cur_dim,
                    actual_dim=cached_dim_int,
                    reason=(
                        f"检测到向量配置变更（缓存: {cached_backend}/{cached_model}，"
                        f"当前: {cur_backend}/{cur_model}）"
                    ),
                ),
            )
        if cur_dim is not None and cached_dim_int is not None and cached_dim_int != cur_dim:
            return (
                False,
                build_dimension_rebuild_hint(
                    expected_dim=cur_dim,
                    actual_dim=cached_dim_int,
                    reason="检测到索引向量维度变更",
                ),
            )
        if cur_backend == "api" and not isinstance(raw.get("embeddings"), list):
            return (
                False,
                build_dimension_rebuild_hint(
                    expected_dim=cur_dim,
                    actual_dim=cached_dim_int,
                    reason="检测到缓存缺少 API 向量矩阵",
                ),
            )
        return True, None

    def build_index(
        self,
        *,
        force: bool = False,
        auto_rebuild_on_dim_change: bool = True,
    ) -> int:
        """构建或加载持久化分块/向量索引，返回分块总数。"""
        self.last_index_notice = None
        if not force and self.cache_path.exists():
            compatible, hint = self.check_cache_compatibility()
            if not compatible:
                self.last_index_notice = hint
                if not auto_rebuild_on_dim_change:
                    raise EmbeddingDimensionError(
                        hint or build_dimension_rebuild_hint(expected_dim=None, actual_dim=None)
                    )
            else:
                try:
                    raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        raw_chunks = raw
                        precomputed = None
                    else:
                        raw_chunks = raw.get("chunks") or []
                        raw_emb = raw.get("embeddings")
                        precomputed = (
                            np.asarray(raw_emb, dtype=np.float32)
                            if isinstance(raw_emb, list) and raw_emb
                            else None
                        )
                    new_chunks = [DocumentChunk.model_validate(item) for item in raw_chunks]
                    new_retriever = HybridRetriever(
                        new_chunks,
                        settings=self.settings,
                        encoder=self._custom_encoder,
                        rerank_client=self._custom_rerank_client,
                        precomputed_embeddings=precomputed,
                    )
                    if self.retriever is not None:
                        self.retriever.close()
                    self.chunks = new_chunks
                    self.retriever = new_retriever
                    return len(self.chunks)
                except (BackendConfigError, EmbeddingDimensionError):
                    raise
                except Exception:  # noqa: BLE001
                    pass

        parse_mode = "naive" if self.variant == "naive_dense" else "enhanced"
        new_chunks = load_corpus(self.sandbox_dir, mode=parse_mode)
        new_retriever = HybridRetriever(
            new_chunks,
            settings=self.settings,
            encoder=self._custom_encoder,
            rerank_client=self._custom_rerank_client,
        )
        if self.retriever is not None:
            self.retriever.close()
        self.chunks = new_chunks
        self.retriever = new_retriever

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload: dict[str, Any] = {
            "schema_version": 2,
            "index_meta": {
                "embedding_backend": self.settings.embedding_backend,
                "embedding_model": self._effective_embedding_model_id(),
                "embedding_dim": new_retriever.embedding_dim,
                "chunk_count": len(self.chunks),
            },
            "chunks": [c.model_dump() for c in self.chunks],
        }
        if self.settings.embedding_backend == "api" and new_retriever.dense_matrix.size > 0:
            cache_payload["embeddings"] = np.round(new_retriever.dense_matrix, 6).tolist()
        self.cache_path.write_text(
            json.dumps(cache_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return len(self.chunks)

    def ensure_ready(self) -> HybridRetriever:
        if self.retriever is None:
            self.build_index(force=False)
        assert self.retriever is not None
        return self.retriever

    def _build_trace_evidence_snippets(
        self,
        retrieved: list[RetrievedChunk],
        *,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """生成落盘 Trace 用的轻量引用来源片段摘要（便于前端回放面板直接呈现）。"""
        snippets: list[dict[str, Any]] = []
        for r in retrieved[:limit]:
            snippets.append(
                {
                    "chunk_id": r.chunk.chunk_id,
                    "source_file": r.chunk.source_file,
                    "page_start": r.chunk.page_start,
                    "page_end": r.chunk.page_end,
                    "section": r.chunk.section,
                    "rerank_score": r.rerank_score,
                    "rrf_score": r.rrf_score,
                    "excerpt": r.chunk.content[:240],
                }
            )
        return snippets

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
                "parent_content": r.chunk.parent_content[:2200],
            }
            for r in retrieved
        ]

    def _build_live_messages(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        history: list[dict[str, str]] | None,
        *,
        use_parent_context: bool = True,
    ) -> list[dict[str, str]]:
        context_blocks: list[str] = []
        used_chars = 0
        for r in retrieved[:4]:
            body = r.chunk.parent_content if use_parent_context else r.chunk.content
            block = (
                f"[{r.chunk.chunk_id}] 来源={r.chunk.source_file} "
                f"页码=P{r.chunk.page_start}-P{r.chunk.page_end} 章节={r.chunk.section}\n{body}\n"
            )
            if used_chars + len(block) > self.settings.max_context_chars:
                block = block[: max(240, self.settings.max_context_chars - used_chars)]
            context_blocks.append(block)
            used_chars += len(block)
            if used_chars >= self.settings.max_context_chars:
                break

        compressed = compress_history(history, max_chars=800, max_turns=4)
        hist_text = "\n".join(f"{m['role']}: {m['content']}" for m in compressed["messages"])

        system_prompt = (
            "你是 OpsAgent Studio 的企业级运维知识库问答助手。"
            "请严格基于给定检索证据用简体中文回答，原样保留证据中的错误码、参数名、数值阈值与标准处置动作，严禁编造证据中不存在的事实。"
            "在 answer 文本中用 [chunk_id] 标明引用出处（例如 [err_01]）。"
            "只输出一个合法 JSON 对象，字段必须严格为："
            '{"answer": "基于证据的简洁准确回答（含 [chunk_id]）", "citations": ["实际引用的chunk_id"], "confidence": 0.9}。'
        )
        user_prompt = (
            (f"历史对话:\n{hist_text}\n\n" if hist_text else "")
            + f"用户问题: {question}\n\n"
            + "检索证据:\n"
            + "\n---\n".join(context_blocks)
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _parse_live_response(
        self,
        resp: Any,
        retrieved: list[RetrievedChunk],
    ) -> dict[str, Any]:
        raw = resp.content.strip()
        try:
            obj = _extract_json_object(raw)
            validated = _LiveRAGDraftSchema.model_validate(obj)
            cits = [str(c).strip() for c in validated.citations if str(c).strip()]
            if not cits and retrieved:
                cits = [retrieved[0].chunk.chunk_id]
            return {
                "answer": validated.answer.strip(),
                "citations": cits,
                "confidence": float(validated.confidence),
                "tokens_in": int(resp.tokens_in),
                "tokens_out": int(resp.tokens_out),
                "model": resp.model,
                "llm_degraded": bool(resp.degraded),
                "llm_degrade_reason": resp.degrade_reason,
            }
        except Exception:  # noqa: BLE001
            return {
                "answer": raw,
                "citations": [retrieved[0].chunk.chunk_id] if retrieved else [],
                "confidence": 0.65,
                "tokens_in": int(resp.tokens_in),
                "tokens_out": int(resp.tokens_out),
                "model": resp.model,
                "llm_degraded": bool(resp.degraded),
                "llm_degrade_reason": resp.degrade_reason,
            }

    async def _generate_live_draft(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        history: list[dict[str, str]] | None,
        *,
        use_parent_context: bool = True,
    ) -> dict[str, Any]:
        """在 live 模式下异步调用 OpenAI/DashScope 兼容接口生成严格 JSON 结构的带引用回答。"""
        messages = self._build_live_messages(
            question, retrieved, history, use_parent_context=use_parent_context
        )
        resp = await self.llm_client.chat(
            messages,
            temperature=0.1,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        return self._parse_live_response(resp, retrieved)

    def _generate_live_draft_sync(
        self,
        question: str,
        retrieved: list[RetrievedChunk],
        history: list[dict[str, str]] | None,
        *,
        use_parent_context: bool = True,
    ) -> dict[str, Any]:
        """在 live 模式下同步调用 OpenAI/DashScope 兼容接口（避免嵌套事件循环）。"""
        messages = self._build_live_messages(
            question, retrieved, history, use_parent_context=use_parent_context
        )
        resp = self.llm_client.chat_sync(
            messages,
            temperature=0.1,
            max_tokens=700,
            response_format={"type": "json_object"},
        )
        return self._parse_live_response(resp, retrieved)

    def _should_use_live(self, mode: str | None) -> bool:
        eff_mode = mode or self.settings.llm_mode
        return eff_mode == "live" and bool(self.settings.effective_api_key())

    def query(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: str | None = None,
        simulate_rerank_timeout: bool = False,
        simulate_rerank_error: bool = False,
        override_draft: dict[str, Any] | None = None,
    ) -> RAGAnswer:
        """同步执行完整 RAG 链路（兼容 3 组消融变体：naive_dense / hybrid_rrf / full）。"""
        retriever = self.ensure_ready()
        tracer = TraceRecorder(
            traces_dir=self.traces_dir, settings=self.settings, persist=self.persist_traces
        )
        use_guardrails = self.variant == "full"
        use_parent = self.variant != "naive_dense"
        eff_mode = mode or self.settings.llm_mode
        use_live = self._should_use_live(eff_mode)
        t_query_start = time.perf_counter()
        retrieval_ms = 0.0
        rerank_ms = 0.0
        llm_ms = 0.0

        with tracer.span(
            "rag_query",
            "rag_pipeline",
            {"variant": self.variant, "mode": "live" if use_live else "replay", "query": question[:120]},
        ):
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
                t_ret_start = time.perf_counter()
                if self.variant == "naive_dense":
                    retrieved = retriever.search_dense_only(rewritten, top_k=top_k)
                    retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000.0, 2)
                elif self.variant == "hybrid_rrf":
                    retrieved = retriever.search_hybrid(rewritten, top_k=top_k, candidate_k=20)
                    retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000.0, 2)
                else:
                    candidates = retriever.search_hybrid(rewritten, top_k=max(12, top_k * 2), candidate_k=24)
                    retrieval_ms = round((time.perf_counter() - t_ret_start) * 1000.0, 2)
                    sp_ret.attributes["candidate_count"] = len(candidates)
                    with tracer.span("rerank", "retriever") as sp_rr:
                        t_rr_start = time.perf_counter()
                        retrieved, degraded, degrade_reason = retriever.rerank(
                            rewritten,
                            candidates,
                            top_k=top_k,
                            simulate_timeout=simulate_rerank_timeout,
                            simulate_error=simulate_rerank_error,
                        )
                        rerank_ms = round((time.perf_counter() - t_rr_start) * 1000.0, 2)
                        if degraded:
                            sp_rr.status = "degraded"
                            sp_rr.attributes["degrade_reason"] = degrade_reason
                sp_ret.attributes["returned_count"] = len(retrieved)
                sp_ret.attributes["top_sources"] = [r.chunk.source_file for r in retrieved[:5]]
                sp_ret.attributes["evidence_snippets"] = self._build_trace_evidence_snippets(retrieved)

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
                        self.last_usage = {
                            "tokens_in": 0,
                            "tokens_out": 0,
                            "model": "refusal-gate",
                            "llm_degraded": False,
                        }
                        self.last_timings = {
                            "retrieval_ms": retrieval_ms,
                            "rerank_ms": rerank_ms,
                            "llm_ms": 0.0,
                            "total_ms": round((time.perf_counter() - t_query_start) * 1000.0, 2),
                        }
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
                            mode="live" if use_live else "replay",
                            evidence=self._build_evidence_payload(retrieved[:3]),
                        )

            # Step 4: 答案生成（支持 live / replay 及测试注入 override_draft）
            with tracer.span("generate_answer", "llm") as sp_gen:
                t_llm_start = time.perf_counter()
                if override_draft is not None:
                    draft = dict(override_draft)
                elif use_live:
                    draft = self._generate_live_draft_sync(
                        question,
                        retrieved,
                        history,
                        use_parent_context=use_parent,
                    )
                    sp_gen.attributes["model"] = draft.get("model", self.settings.llm_model)
                    if draft.get("llm_degraded"):
                        sp_gen.status = "degraded"
                        sp_gen.attributes["llm_degrade_reason"] = draft.get("llm_degrade_reason")
                else:
                    draft = self.replay_engine.generate_rag_draft(
                        question,
                        retrieved,
                        use_parent_context=use_parent,
                    )
                llm_ms = round((time.perf_counter() - t_llm_start) * 1000.0, 2)
                sp_gen.tokens_in = int(draft.get("tokens_in", 0))
                sp_gen.tokens_out = int(draft.get("tokens_out", 0))
                self.last_usage = {
                    "tokens_in": sp_gen.tokens_in,
                    "tokens_out": sp_gen.tokens_out,
                    "model": str(draft.get("model", "deterministic-replay" if not use_live else self.settings.llm_model)),
                    "llm_degraded": bool(draft.get("llm_degraded", False)),
                }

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
                            "citations": final_citations,
                        }
                    )
            else:
                final_citations = raw_citations

            self.last_timings = {
                "retrieval_ms": retrieval_ms,
                "rerank_ms": rerank_ms,
                "llm_ms": llm_ms,
                "total_ms": round((time.perf_counter() - t_query_start) * 1000.0, 2),
            }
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
                mode="live" if use_live else "replay",
                evidence=self._build_evidence_payload(retrieved),
            )

    async def aquery(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: str | None = None,
        simulate_rerank_timeout: bool = False,
        simulate_rerank_error: bool = False,
    ) -> RAGAnswer:
        """异步执行完整 RAG 链路（专供 FastAPI 异步路由使用，不阻塞事件循环）。"""
        return await asyncio.to_thread(
            self.query,
            question,
            history=history,
            top_k=top_k,
            mode=mode,
            simulate_rerank_timeout=simulate_rerank_timeout,
            simulate_rerank_error=simulate_rerank_error,
        )

    async def stream_query(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
        top_k: int = 5,
        mode: str | None = None,
        simulate_rerank_timeout: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步 SSE 事件生成器，将同步检索/重排/离线生成卸载出事件循环并落盘 Trace。"""
        retriever = await asyncio.to_thread(self.ensure_ready)
        tracer = TraceRecorder(
            traces_dir=self.traces_dir, settings=self.settings, persist=self.persist_traces
        )
        use_guardrails = self.variant == "full"
        use_parent = self.variant != "naive_dense"
        eff_mode = mode or self.settings.llm_mode
        use_live = self._should_use_live(eff_mode)
        t_start = time.perf_counter()

        with tracer.span(
            "rag_query_stream",
            "rag_pipeline",
            {"variant": self.variant, "mode": "live" if use_live else "replay", "query": question[:120]},
        ):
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

            yield {
                "event": "intent",
                "data": {
                    "intent": intent,
                    "rewritten_query": rewritten,
                    "history_dropped_turns": hist_info["dropped_turns"],
                    "trace_id": tracer.trace_id,
                    "mode": "live" if use_live else "replay",
                    "variant": self.variant,
                },
            }

            if self.variant == "naive_dense":
                with tracer.span("retrieval", "retriever", {"variant": self.variant}) as sp_ret:
                    retrieved = await asyncio.to_thread(
                        retriever.search_dense_only, rewritten, top_k=top_k
                    )
                    sp_ret.attributes["returned_count"] = len(retrieved)
                sp_ret.attributes["top_sources"] = [r.chunk.source_file for r in retrieved[:5]]
                sp_ret.attributes["evidence_snippets"] = self._build_trace_evidence_snippets(retrieved)
                degraded, degrade_reason = False, None
                yield {
                    "event": "retrieval",
                    "data": {
                        "candidate_count": len(retrieved),
                        "top_sources": [c.chunk.source_file for c in retrieved[:5]],
                        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    },
                }
            elif self.variant == "hybrid_rrf":
                with tracer.span("retrieval", "retriever", {"variant": self.variant}) as sp_ret:
                    retrieved = await asyncio.to_thread(
                        retriever.search_hybrid, rewritten, top_k=top_k, candidate_k=20
                    )
                    sp_ret.attributes["returned_count"] = len(retrieved)
                sp_ret.attributes["top_sources"] = [r.chunk.source_file for r in retrieved[:5]]
                sp_ret.attributes["evidence_snippets"] = self._build_trace_evidence_snippets(retrieved)
                degraded, degrade_reason = False, None
                yield {
                    "event": "retrieval",
                    "data": {
                        "candidate_count": len(retrieved),
                        "top_sources": [c.chunk.source_file for c in retrieved[:5]],
                        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    },
                }
            else:
                with tracer.span("retrieval", "retriever", {"variant": self.variant}) as sp_ret:
                    candidates = await asyncio.to_thread(
                        retriever.search_hybrid,
                        rewritten,
                        top_k=max(12, top_k * 2),
                        candidate_k=24,
                    )
                    sp_ret.attributes["candidate_count"] = len(candidates)
                yield {
                    "event": "retrieval",
                    "data": {
                        "candidate_count": len(candidates),
                        "top_sources": [c.chunk.source_file for c in candidates[:5]],
                        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    },
                }
                with tracer.span("rerank", "retriever") as sp_rr:
                    retrieved, degraded, degrade_reason = await asyncio.to_thread(
                        retriever.rerank,
                        rewritten,
                        candidates,
                        top_k=top_k,
                        simulate_timeout=simulate_rerank_timeout,
                    )
                    if degraded:
                        sp_rr.status = "degraded"
                        sp_rr.attributes["degrade_reason"] = degrade_reason
                    sp_rr.attributes["returned_count"] = len(retrieved)
                yield {
                    "event": "rerank",
                    "data": {
                        "degraded": degraded,
                        "degrade_reason": degrade_reason,
                        "top_chunks": [r.chunk.chunk_id for r in retrieved],
                        "latency_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
                    },
                }

            if use_guardrails:
                with tracer.span("refusal_gate", "guardrails") as sp_ref:
                    refused, refusal_reason = await asyncio.to_thread(
                        should_refuse,
                        question,
                        intent,
                        retrieved,
                        min_evidence_score=self.settings.min_evidence_score,
                    )
                    sp_ref.attributes["refused"] = refused
                    if refused:
                        sp_ref.attributes["refusal_reason"] = refusal_reason
                if refused:
                    answer_obj = RAGAnswer(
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
                        mode="live" if use_live else "replay",
                        evidence=self._build_evidence_payload(retrieved[:3]),
                    )
                    yield {"event": "answer", "data": {"text": answer_obj.answer, "refused": True, "refusal_reason": refusal_reason}}
                    yield {"event": "citation", "data": {"citations": [], "evidence": answer_obj.evidence}}
                    yield {"event": "done", "data": answer_obj.model_dump()}
                    return

            with tracer.span("generate_answer", "llm") as sp_gen:
                if use_live:
                    draft = await self._generate_live_draft(
                        question, retrieved, history, use_parent_context=use_parent
                    )
                    sp_gen.attributes["model"] = draft.get("model", self.settings.llm_model)
                    if draft.get("llm_degraded"):
                        sp_gen.status = "degraded"
                        sp_gen.attributes["llm_degrade_reason"] = draft.get("llm_degrade_reason")
                else:
                    draft = await asyncio.to_thread(
                        self.replay_engine.generate_rag_draft,
                        question,
                        retrieved,
                        use_parent_context=use_parent,
                    )
                sp_gen.tokens_in = int(draft.get("tokens_in", 0))
                sp_gen.tokens_out = int(draft.get("tokens_out", 0))
                self.last_usage = {
                    "tokens_in": sp_gen.tokens_in,
                    "tokens_out": sp_gen.tokens_out,
                    "model": str(draft.get("model", "deterministic-replay" if not use_live else self.settings.llm_model)),
                    "llm_degraded": bool(draft.get("llm_degraded", False)),
                }

            with tracer.span("citation_validation", "guardrails") as sp_cit:
                check = validate_and_repair_citations([str(c) for c in draft.get("citations", [])], retrieved)
                final_citations = check["citations"] if use_guardrails else [str(c) for c in draft.get("citations", [])]
                sp_cit.attributes.update(
                    {
                        "repaired": check["repaired"],
                        "invalid_count": len(check["invalid_citations"]),
                        "citations": final_citations,
                        "evidence_snippets": self._build_trace_evidence_snippets(retrieved),
                    }
                )

            answer_text = str(draft.get("answer", "")).strip()

            # 按分片推送 token 事件
            step = 28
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
                mode="live" if use_live else "replay",
                evidence=self._build_evidence_payload(retrieved),
            )
            yield {"event": "citation", "data": {"citations": final_citations, "evidence": answer_obj.evidence}}
            yield {"event": "done", "data": answer_obj.model_dump()}
