"""单元测试：覆盖混合检索 RRF、Rerank 超时/异常优雅降级、多轮滑窗压缩、拒答门控、Citation 校验与 SSE 流式契约。"""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from opsagent.config import Settings
from opsagent.core.schemas import RAGAnswer
from opsagent.core.tracing import TraceRecorder
from opsagent.rag_engine.guardrails import (
    classify_intent,
    compress_history,
    rewrite_query,
    validate_and_repair_citations,
)
from opsagent.rag_engine.pipeline import RAGPipeline
from opsagent.rag_engine.retriever import HybridRetriever
from opsagent.sandbox_seed import seed_all


@pytest.fixture(scope="module")
def full_pipeline() -> RAGPipeline:
    cfg = Settings(LLM_MODE="replay", RERANK_TIMEOUT_SEC=1.0)
    seed_all(cfg)
    pipe = RAGPipeline(settings=cfg, variant="full", persist_traces=True)
    pipe.build_index(force=True)
    return pipe


def test_hybrid_bm25_dense_rrf_retrieves_exact_error_code(full_pipeline: RAGPipeline) -> None:
    """验证混合检索能够精准召回位于跨页第 2 页的 ERR-6002 与对应处置动作。"""
    ans = full_pipeline.query("ERR-6002 的重试策略是什么？max.poll.records 建议调低至多少？")
    assert isinstance(ans, RAGAnswer)
    assert ans.refused is False
    assert ans.degraded is False
    assert "ERR-6002" in ans.answer or "50" in ans.answer
    assert len(ans.citations) >= 1
    assert ans.confidence > 0.35

    # 验证 Trace 已落盘 JSONL
    spans = TraceRecorder.load_trace(ans.trace_id, traces_dir=full_pipeline.settings.traces_dir)
    assert len(spans) >= 3
    assert any(s.name == "rerank" for s in spans)


def test_rerank_timeout_and_error_graceful_degradation() -> None:
    """验证 Rerank 超时与异常均可自动优雅降级为 RRF 结果，并显式标记 degraded=True。"""
    cfg = Settings(LLM_MODE="replay", RERANK_TIMEOUT_SEC=0.05)
    pipe = RAGPipeline(settings=cfg, variant="full", persist_traces=False)
    pipe.build_index(force=False)

    ans_timeout = pipe.query("HikariCP maximumPoolSize 生产推荐值是多少？", simulate_rerank_timeout=True)
    assert ans_timeout.degraded is True
    assert ans_timeout.degrade_reason is not None
    assert "rerank_timeout" in ans_timeout.degrade_reason
    assert ans_timeout.refused is False
    assert len(ans_timeout.citations) >= 1

    ans_err = pipe.query("HikariCP maximumPoolSize 生产推荐值是多少？", simulate_rerank_error=True)
    assert ans_err.degraded is True
    assert ans_err.degrade_reason is not None
    assert "rerank_error" in ans_err.degrade_reason
    assert ans_err.refused is False


def test_multiturn_history_sliding_window_compression_and_rewrite() -> None:
    """验证多轮历史严格受字符/轮次预算约束，且指代词问题能借助历史改写补全错误码。"""
    long_history = [
        {"role": "user", "content": f"第 {i} 轮排查日志 " + ("细节" * 120)}
        for i in range(10)
    ]
    long_history.append({"role": "user", "content": "线上报 ERR-2001 连接池满"})
    long_history.append({"role": "assistant", "content": "请先检查慢 SQL 与最大连接数配置"})

    compressed = compress_history(long_history, max_chars=450, max_turns=6)
    assert compressed["total_chars"] <= 450
    assert compressed["dropped_turns"] >= 6
    assert any("ERR-2001" in m["content"] for m in compressed["messages"])

    rewritten = rewrite_query("它应该怎么排查止血？", history=long_history)
    assert "ERR-2001" in rewritten
    assert classify_intent("今天天气怎么样") == "out_of_scope"
    assert classify_intent("ERR-3002 级别是多少") == "table_spec"


def test_low_confidence_and_out_of_scope_refusal_gate(full_pipeline: RAGPipeline) -> None:
    """验证日常超纲、未收录外部中间件及不存在的错误码均触发拒答门控且不捏造引用。"""
    cases = [
        "今天北京天气预报怎么样，适合出门吗？",
        "错误码 ERR-9999 的标准处置动作是什么？",
        "ClickHouse MergeTree 的 background_pool_size 推荐配多少？",
    ]
    for q in cases:
        ans = full_pipeline.query(q)
        assert ans.refused is True, f"问题应当触发拒答：{q}"
        assert ans.refusal_reason
        assert ans.citations == []
        assert ans.confidence == 0.0


def test_invalid_citation_intercepted_and_repaired(full_pipeline: RAGPipeline) -> None:
    """验证模型伪造非法 chunk_id 时，护栏自动剔除非法引用并安全修复为真实证据引用。"""
    retrieved = full_pipeline.ensure_ready().search_hybrid("ERR-1005 路由权重漂移", top_k=5)
    check = validate_and_repair_citations(["fake_chunk_9999", "non_existent_id"], retrieved)
    assert check["repaired"] is True
    assert len(check["invalid_citations"]) == 2
    assert check["citations"] == [retrieved[0].chunk.chunk_id]

    # 通过 pipeline 注入含伪造引用的 draft，验证端到端输出契约绝不包含非法 citation
    ans = full_pipeline.query(
        "ERR-1005 为什么会引发 502？",
        override_draft={
            "answer": "路由权重漂移指向已下线节点引发 502。",
            "citations": ["forged_cid_001"],
            "confidence": 0.88,
        },
    )
    valid_ids = {ev["chunk_id"] for ev in ans.evidence}
    assert "forged_cid_001" not in ans.citations
    assert len(ans.citations) == 1
    assert ans.citations[0] in valid_ids


@pytest.mark.asyncio
async def test_rag_stream_query_sse_event_sequence(full_pipeline: RAGPipeline) -> None:
    """验证异步 SSE 流式接口按 intent -> retrieval -> rerank -> token -> citation -> done 顺序输出。"""
    events: list[str] = []
    final_payload: dict | None = None
    async for evt in full_pipeline.stream_query("payment-gateway 熔断触发条件是多少？"):
        events.append(evt["event"])
        if evt["event"] == "done":
            final_payload = evt["data"]

    assert events[0] == "intent"
    assert "retrieval" in events
    assert "rerank" in events
    assert "token" in events
    assert "citation" in events
    assert events[-1] == "done"
    assert final_payload is not None
    parsed = RAGAnswer.model_validate(final_payload)
    assert parsed.refused is False
    assert len(parsed.citations) >= 1


def test_refusal_gate_blocks_3digit_error_code_and_unknown_tech_params(
    full_pipeline: RAGPipeline,
) -> None:
    """验证 M-3：未知 3 位错误码与未收录技术配置参数/命令标识符触发诚实拒答。"""
    cases = [
        "错误码 ERR-999 的标准处置流程是什么？",
        "PostgreSQL 的 autovacuum_naptime 生产推荐值是多少？",
        "Kubernetes HPA 的 stabilizationWindowSeconds 推荐配置多少秒？",
        "MySQL 的 innodb_buffer_pool_size 应该设为物理内存的多少？",
        "Redis 的 MIGRATE 命令在生产迁移槽位时如何配置超时？",
    ]
    for q in cases:
        ans = full_pipeline.query(q)
        assert ans.refused is True, f"问题应触发拒答门控：{q}"
        assert ans.citations == []
        assert ans.confidence == 0.0


def test_non_local_embedding_and_rerank_backend_raise_explicit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证非法后端或 api 后端缺 Key 时显式抛 ValueError，绝不静默回退到 local。"""
    for var in (
        "OPENAI_API_KEY",
        "DASHSCOPE_API_KEY",
        "EMBEDDING_API_KEY",
        "RERANK_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="EMBEDDING_BACKEND"):
        Settings(LLM_MODE="replay", EMBEDDING_BACKEND="unsupported")

    with pytest.raises(ValueError, match="RERANK_BACKEND"):
        Settings(LLM_MODE="replay", RERANK_BACKEND="unsupported")

    with pytest.raises(ValueError, match="EMBEDDING_BACKEND"):
        Settings(
            LLM_MODE="replay",
            EMBEDDING_BACKEND="api",
            OPENAI_API_KEY="",
            DASHSCOPE_API_KEY="",
            EMBEDDING_API_KEY="",
        )

    with pytest.raises(ValueError, match="RERANK_BACKEND"):
        Settings(
            LLM_MODE="replay",
            RERANK_BACKEND="api",
            OPENAI_API_KEY="",
            DASHSCOPE_API_KEY="",
            RERANK_API_KEY="",
        )

    # 防御性校验：即使绕过 Pydantic 构造，HybridRetriever 也会显式拒绝非法后端或无 Key 的 api 后端
    forged_emb = Settings.model_construct(embedding_backend="unsupported", rerank_backend="local")
    with pytest.raises(ValueError, match="EMBEDDING_BACKEND"):
        HybridRetriever([], settings=forged_emb)

    forged_rr = Settings.model_construct(embedding_backend="local", rerank_backend="unsupported")
    with pytest.raises(ValueError, match="RERANK_BACKEND"):
        HybridRetriever([], settings=forged_rr)

    forged_api_no_key = Settings.model_construct(
        embedding_backend="api",
        rerank_backend="local",
        embedding_api_key="",
        openai_api_key="",
        dashscope_api_key="",
        embedding_base_url="https://api.example.com/v1",
        openai_base_url="https://api.example.com/v1",
        embedding_model="text-embedding-v3",
        embedding_dimensions=None,
        embedding_batch_size=10,
        embedding_timeout_sec=5.0,
        embedding_max_retries=0,
    )
    with pytest.raises(ValueError, match="API Key"):
        HybridRetriever([], settings=forged_api_no_key)


def test_hybrid_retriever_reuses_thread_pool_and_closes_cleanly(
    full_pipeline: RAGPipeline,
) -> None:
    """验证 M-5：HybridRetriever 复用实例级线程池并支持 close() 安全释放。"""
    cfg = Settings(LLM_MODE="replay", RERANK_TIMEOUT_SEC=1.0)
    retriever = HybridRetriever(full_pipeline.chunks[:16], settings=cfg)
    try:
        pool_before = retriever._rerank_executor
        assert pool_before is not None
        candidates = retriever.search_hybrid("ERR-4003", top_k=5)
        retriever.rerank("ERR-4003", candidates, top_k=3)
        retriever.rerank("ERR-4003", candidates, top_k=3)
        assert retriever._rerank_executor is pool_before
    finally:
        retriever.close()
    assert retriever._closed is True
    assert retriever._rerank_executor is None


@pytest.mark.asyncio
async def test_rag_stream_query_does_not_block_event_loop() -> None:
    """验证 M-5：RAG stream_query（含模拟 Rerank 超时阻塞）不阻塞 FastAPI 事件循环。"""
    cfg = Settings(LLM_MODE="replay", RERANK_TIMEOUT_SEC=0.12)
    with RAGPipeline(settings=cfg, variant="full", persist_traces=False) as pipe:
        pipe.build_index(force=False)
        ticks = 0
        finished = False

        async def _heartbeat() -> None:
            nonlocal ticks
            while not finished:
                ticks += 1
                await asyncio.sleep(0.02)

        hb_task = asyncio.create_task(_heartbeat())
        try:
            events: list[str] = []
            async for evt in pipe.stream_query(
                "PostgreSQL 的 statement_timeout 推荐值是多少？",
                simulate_rerank_timeout=True,
            ):
                events.append(evt["event"])
            assert events[-1] == "done"
        finally:
            finished = True
            await hb_task

        assert ticks >= 3, f"事件循环疑似被阻塞，心跳仅推进 {ticks} 次"


def test_trace_recorder_blocks_path_traversal(tmp_path: Path) -> None:
    """验证 Minor-7：TraceRecorder.load_trace 对路径穿越参数抛出 ValueError。"""
    for bad_id in ("../secret", "..\\secret", "nested/trace_01", "nested\\trace_01"):
        with pytest.raises(ValueError):
            TraceRecorder.load_trace(bad_id, traces_dir=tmp_path)
