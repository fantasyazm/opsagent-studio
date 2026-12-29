"""单元测试：覆盖 EMBEDDING_BACKEND=api 与 RERANK_BACKEND=api 的 Mock HTTP、超时、401/500、维度校验、缺 Key 报错与维度变更重建索引提示。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from opsagent.config import Settings
from opsagent.core.schemas import DocumentChunk
from opsagent.rag_engine.backends import (
    ApiDenseEncoder,
    ApiRerankClient,
    BackendConfigError,
    EmbeddingAPIError,
    EmbeddingDimensionError,
    RerankAPIError,
)
from opsagent.rag_engine.pipeline import RAGPipeline
from opsagent.rag_engine.retriever import HybridRetriever


def _make_sample_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            chunk_id="chk_01",
            parent_id="p_01",
            doc_id="doc_01",
            source_file="runbooks_pdf/01_microservice_error_codes.pdf",
            page_start=1,
            page_end=2,
            section="表 1-1 错误码",
            content="ERR-4003 属于 payment-gateway，级别 P0，熔断转异步对账。",
            parent_content="ERR-4003 属于 payment-gateway，级别 P0，熔断转异步对账。",
            is_table=True,
        ),
        DocumentChunk(
            chunk_id="chk_02",
            parent_id="p_02",
            doc_id="doc_02",
            source_file="runbooks_pdf/02_db_connection_pool_tuning.pdf",
            page_start=1,
            page_end=2,
            section="表 2-1 数据库参数",
            content="PostgreSQL statement_timeout 生产推荐值为 8000ms。",
            parent_content="PostgreSQL statement_timeout 生产推荐值为 8000ms。",
            is_table=True,
        ),
        DocumentChunk(
            chunk_id="chk_03",
            parent_id="p_03",
            doc_id="doc_03",
            source_file="runbooks_md/08_postmortem_kafka_consumer_lag.md",
            page_start=1,
            page_end=1,
            section="Kafka 积压止血",
            content="调低 max.poll.records 至 50 并扩容消费组副本。",
            parent_content="调低 max.poll.records 至 50 并扩容消费组副本。",
            is_table=False,
        ),
    ]


def _make_deterministic_vec(text: str, dim: int = 4) -> list[float]:
    vec = [0.05] * dim
    if "ERR-4003" in text or "payment" in text:
        vec[0] = 1.0
    elif "statement_timeout" in text or "PostgreSQL" in text:
        vec[1] = 1.0
    elif "Kafka" in text or "max.poll.records" in text:
        vec[2] = 1.0
    else:
        vec[dim - 1] = 1.0
    return vec


def test_api_embedding_mock_http_success_batching_and_index_alignment() -> None:
    """验证 OpenAI-compatible Embeddings 批量分片、乱序 index 重排、L2 归一化及 HybridRetriever 检索闭环。"""
    seen_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/embeddings")
        assert request.headers.get("authorization") == "Bearer test-emb-key"
        body = json.loads(request.content.decode("utf-8"))
        inputs = body["input"]
        seen_batches.append(inputs)
        # 故意倒序返回 index，验证客户端严格按 index 对齐
        data = [
            {"index": i, "embedding": _make_deterministic_vec(txt, dim=4)}
            for i, txt in reversed(list(enumerate(inputs)))
        ]
        return httpx.Response(200, json={"object": "list", "data": data})

    transport = httpx.MockTransport(handler)
    encoder = ApiDenseEncoder(
        api_key="test-emb-key",
        base_url="https://api.example.com/v1",
        model="text-embedding-v3",
        dimensions=4,
        batch_size=2,
        timeout_sec=5.0,
        max_retries=1,
        retry_backoff_sec=0.0,
        transport=transport,
    )
    try:
        chunks = _make_sample_chunks()
        cfg = Settings(
            LLM_MODE="replay",
            EMBEDDING_BACKEND="api",
            EMBEDDING_API_KEY="test-emb-key",
            EMBEDDING_DIMENSIONS=4,
            RERANK_BACKEND="local",
        )
        with HybridRetriever(chunks, settings=cfg, encoder=encoder) as retriever:
            # 3 个分块 + batch_size=2 => 2 次分片请求（2 + 1）
            assert len(seen_batches) == 2
            assert [len(b) for b in seen_batches] == [2, 1]
            assert retriever.embedding_dim == 4
            norms = np.linalg.norm(retriever.dense_matrix, axis=1)
            assert np.allclose(norms, 1.0, atol=1e-4)

            hits = retriever.search_dense_only("PostgreSQL statement_timeout 是多少", top_k=2)
            assert len(hits) == 2
            assert hits[0].chunk.chunk_id == "chk_02"
    finally:
        encoder.close()


def test_api_embedding_retries_500_and_timeout_and_fails_fast_on_401() -> None:
    """验证 Embeddings 客户端对 500/超时执行指数退避重试，对 401 立即失败且不泄露密钥。"""
    # 1) 401 立即失败，不重试
    calls_401 = 0

    def h401(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_401
        calls_401 += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API key"}})

    mock_secret = "sk" + "-mock-never-appear-in-error"
    enc_401 = ApiDenseEncoder(
        api_key=mock_secret,
        base_url="https://api.example.com/v1",
        max_retries=2,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h401),
    )
    try:
        with pytest.raises(EmbeddingAPIError) as exc_info:
            enc_401.encode_batch(["hello"])
        assert exc_info.value.status_code == 401
        assert calls_401 == 1
        assert mock_secret not in str(exc_info.value)
    finally:
        enc_401.close()

    # 2) 首次 500，第二次 200 -> 重试成功
    calls_500_recover = 0

    def h500_recover(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_500_recover
        calls_500_recover += 1
        if calls_500_recover == 1:
            return httpx.Response(500, json={"error": {"message": "backend overload"}})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}]})

    enc_rec = ApiDenseEncoder(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        max_retries=2,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h500_recover),
    )
    try:
        mat = enc_rec.encode_batch(["hello"])
        assert calls_500_recover == 2
        assert mat.shape == (1, 3)
    finally:
        enc_rec.close()

    # 3) 持续 500 -> 重试耗尽后抛 EmbeddingAPIError(500)
    calls_500 = 0

    def h500(_req: httpx.Request) -> httpx.Response:
        nonlocal calls_500
        calls_500 += 1
        return httpx.Response(500, text="internal server error")

    enc_500 = ApiDenseEncoder(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        max_retries=2,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h500),
    )
    try:
        with pytest.raises(EmbeddingAPIError) as exc_500:
            enc_500.encode_batch(["hello"])
        assert exc_500.value.status_code == 500
        assert calls_500 == 3
    finally:
        enc_500.close()

    # 4) 请求超时 -> 重试耗尽后抛 EmbeddingAPIError
    calls_to = 0

    def h_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal calls_to
        calls_to += 1
        raise httpx.ReadTimeout("timed out", request=req)

    enc_to = ApiDenseEncoder(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        timeout_sec=0.2,
        max_retries=1,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h_timeout),
    )
    try:
        with pytest.raises(EmbeddingAPIError, match="超时"):
            enc_to.encode_batch(["hello"])
        assert calls_to == 2
    finally:
        enc_to.close()


def test_api_embedding_dimension_mismatch_and_invalid_payload() -> None:
    """验证返回维数不匹配、批次间维数突变与非法响应格式均抛出明确异常。"""
    # 1) 返回 3 维但配置期望 4 维
    enc_dim = ApiDenseEncoder(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        dimensions=4,
        max_retries=0,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]})
        ),
    )
    try:
        with pytest.raises(EmbeddingDimensionError, match="重建向量索引"):
            enc_dim.encode_batch(["hello"])
    finally:
        enc_dim.close()

    # 2) 返回条数不匹配
    enc_cnt = ApiDenseEncoder(
        api_key="test-key",
        base_url="https://api.example.com/v1",
        max_retries=0,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})
        ),
    )
    try:
        with pytest.raises(EmbeddingAPIError, match="条数不匹配"):
            enc_cnt.encode_batch(["a", "b"])
    finally:
        enc_cnt.close()

    # 3) 缺少 Key 直接报 BackendConfigError（ValueError 子类）
    with pytest.raises(BackendConfigError, match="API Key"):
        ApiDenseEncoder(api_key="", base_url="https://api.example.com/v1")


def test_index_dimension_change_triggers_rebuild_hint_and_strict_error(tmp_path: Path) -> None:
    """验证缓存向量维度变更时输出清晰重建索引提示，严格模式抛错、自动模式重建并记录提示。"""
    # 准备极简沙盒目录（1 份 MD）
    md_dir = tmp_path / "sandbox" / "runbooks_md"
    md_dir.mkdir(parents=True, exist_ok=True)
    (md_dir / "01_test.md").write_text(
        "# 测试手册\n\n## 参数配置\nPostgreSQL statement_timeout 推荐 8000ms。\n",
        encoding="utf-8",
    )
    cache_path = tmp_path / "runtime" / "rag_index_cache_full.json"

    def make_enc(dim: int) -> ApiDenseEncoder:
        def _handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            data = [
                {"index": i, "embedding": _make_deterministic_vec(t, dim=dim)}
                for i, t in enumerate(body["input"])
            ]
            return httpx.Response(200, json={"data": data})

        return ApiDenseEncoder(
            api_key="test-key",
            base_url="https://api.example.com/v1",
            dimensions=dim,
            batch_size=10,
            max_retries=0,
            transport=httpx.MockTransport(_handler),
        )

    cfg_d4 = Settings(
        LLM_MODE="replay",
        EMBEDDING_BACKEND="api",
        EMBEDDING_API_KEY="test-key",
        EMBEDDING_DIMENSIONS=4,
    )
    enc4 = make_enc(4)
    with RAGPipeline(
        settings=cfg_d4,
        sandbox_dir=tmp_path / "sandbox",
        cache_path=cache_path,
        persist_traces=False,
        encoder=enc4,
    ) as pipe4:
        count = pipe4.build_index(force=True)
        assert count >= 1
        assert pipe4.retriever is not None
        assert pipe4.retriever.embedding_dim == 4

    # 切换至 8 维，检验兼容性检查、严格报错与自动重建提示
    cfg_d8 = Settings(
        LLM_MODE="replay",
        EMBEDDING_BACKEND="api",
        EMBEDDING_API_KEY="test-key",
        EMBEDDING_DIMENSIONS=8,
    )
    enc8 = make_enc(8)
    with RAGPipeline(
        settings=cfg_d8,
        sandbox_dir=tmp_path / "sandbox",
        cache_path=cache_path,
        persist_traces=False,
        encoder=enc8,
    ) as pipe8:
        ok, hint = pipe8.check_cache_compatibility()
        assert ok is False
        assert hint is not None
        assert "重建" in hint and "build_index(force=True)" in hint

        with pytest.raises(EmbeddingDimensionError, match="build_index\\(force=True\\)"):
            pipe8.build_index(force=False, auto_rebuild_on_dim_change=False)

        rebuilt_count = pipe8.build_index(force=False, auto_rebuild_on_dim_change=True)
        assert rebuilt_count >= 1
        assert pipe8.last_index_notice is not None and "重建" in pipe8.last_index_notice
        assert pipe8.retriever is not None
        assert pipe8.retriever.embedding_dim == 8

        # 运行期若查询向量维数与索引矩阵不一致，立即抛出带重建提示的 EmbeddingDimensionError
        pipe8.retriever._dense_matrix = np.ones((len(pipe8.chunks), 4), dtype=np.float32)
        with pytest.raises(EmbeddingDimensionError, match="POST /api/v1/rag/ingest"):
            pipe8.retriever.search_dense_only("statement_timeout", top_k=1)


def test_api_rerank_dashscope_and_standard_formats_and_retriever_integration() -> None:
    """验证通用 /rerank 与 DashScope Text Rerank 协议解析及 HybridRetriever.rerank 端到端集成。"""
    # 1) DashScope 原生协议
    captured_ds: dict[str, Any] = {}

    def ds_handler(req: httpx.Request) -> httpx.Response:
        captured_ds["url"] = str(req.url)
        captured_ds["body"] = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "output": {
                    "results": [
                        {"index": 2, "relevance_score": 0.96},
                        {"index": 0, "relevance_score": 0.42},
                        {"index": 1, "relevance_score": 0.11},
                    ]
                }
            },
        )

    ds_client = ApiRerankClient(
        api_key="test-rr-key",
        base_url="https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank",
        model="gte-rerank-v2",
        api_format="auto",
        timeout_sec=2.0,
        max_retries=0,
        transport=httpx.MockTransport(ds_handler),
    )
    try:
        assert ds_client.api_format == "dashscope"
        ranked = ds_client.rerank("Kafka 积压", ["doc0", "doc1", "doc2"], top_n=3)
        assert ranked == [(2, 0.96), (0, 0.42), (1, 0.11)]
        assert captured_ds["body"]["input"]["query"] == "Kafka 积压"
        assert captured_ds["body"]["parameters"]["top_n"] == 3
    finally:
        ds_client.close()

    # 2) 标准 /rerank 协议 + HybridRetriever 集成
    captured_std: dict[str, Any] = {}

    def std_handler(req: httpx.Request) -> httpx.Response:
        captured_std["path"] = req.url.path
        captured_std["body"] = json.loads(req.content.decode("utf-8"))
        # 故意把候选列表中的最后一条打最高分，验证最终排序由远端 Rerank 决定
        n_docs = len(captured_std["body"]["documents"])
        results = [
            {"index": i, "score": 0.95 if i == n_docs - 1 else 0.20}
            for i in range(n_docs)
        ]
        return httpx.Response(200, json={"results": results})

    std_client = ApiRerankClient(
        api_key="test-rr-key",
        base_url="https://rerank.example.com/v1",
        model="bge-reranker-v2-m3",
        api_format="auto",
        timeout_sec=2.0,
        max_retries=0,
        transport=httpx.MockTransport(std_handler),
    )
    cfg = Settings(
        LLM_MODE="replay",
        EMBEDDING_BACKEND="local",
        RERANK_BACKEND="api",
        RERANK_API_KEY="test-rr-key",
        RERANK_TIMEOUT_SEC=2.0,
    )
    chunks = _make_sample_chunks()
    with HybridRetriever(chunks, settings=cfg, rerank_client=std_client) as retriever:
        candidates = retriever.search_hybrid("ERR-4003 PostgreSQL Kafka", top_k=3)
        assert len(candidates) == 3
        expected_top_cid = candidates[-1].chunk.chunk_id
        reranked, degraded, reason = retriever.rerank("ERR-4003 PostgreSQL Kafka", candidates, top_k=3)
        assert captured_std["path"].endswith("/v1/rerank")
        assert degraded is False
        assert reason is None
        assert reranked[0].chunk.chunk_id == expected_top_cid
        assert reranked[0].rerank_score == 0.95


def test_api_rerank_errors_401_500_timeout_invalid_and_graceful_degrade() -> None:
    """验证 Rerank 客户端缺 Key、401/500、超时、越界索引报错及 HybridRetriever 优雅降级 RRF。"""
    with pytest.raises(BackendConfigError, match="API Key"):
        ApiRerankClient(api_key="", base_url="https://rerank.example.com/v1")

    # 401 立即失败
    c401 = 0

    def h401(_r: httpx.Request) -> httpx.Response:
        nonlocal c401
        c401 += 1
        return httpx.Response(401, json={"message": "Unauthorized"})

    rr401 = ApiRerankClient(
        api_key="test-key",
        base_url="https://rerank.example.com/v1",
        max_retries=2,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h401),
    )
    try:
        with pytest.raises(RerankAPIError) as e401:
            rr401.rerank("q", ["d1"])
        assert e401.value.status_code == 401
        assert c401 == 1
    finally:
        rr401.close()

    # 越界 index 校验
    rr_bad = ApiRerankClient(
        api_key="test-key",
        base_url="https://rerank.example.com/v1",
        max_retries=0,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"results": [{"index": 99, "relevance_score": 0.9}]})
        ),
    )
    try:
        with pytest.raises(RerankAPIError, match="越界"):
            rr_bad.rerank("q", ["d1"])
    finally:
        rr_bad.close()

    # 超时报错
    def h_to(req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout", request=req)

    rr_to = ApiRerankClient(
        api_key="test-key",
        base_url="https://rerank.example.com/v1",
        timeout_sec=0.1,
        max_retries=1,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(h_to),
    )
    try:
        with pytest.raises(RerankAPIError, match="超时"):
            rr_to.rerank("q", ["d1"])
    finally:
        rr_to.close()

    # HybridRetriever 在远端 Rerank 500 时优雅降级为 RRF 顺序
    rr_500 = ApiRerankClient(
        api_key="test-key",
        base_url="https://rerank.example.com/v1",
        max_retries=1,
        retry_backoff_sec=0.0,
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="server error")),
    )
    cfg = Settings(
        LLM_MODE="replay",
        EMBEDDING_BACKEND="local",
        RERANK_BACKEND="api",
        RERANK_API_KEY="test-key",
        RERANK_TIMEOUT_SEC=1.0,
    )
    with HybridRetriever(_make_sample_chunks(), settings=cfg, rerank_client=rr_500) as retriever:
        cands = retriever.search_hybrid("ERR-4003", top_k=3)
        reranked, degraded, reason = retriever.rerank("ERR-4003", cands, top_k=3)
        assert degraded is True
        assert reason == "rerank_error:RerankAPIError"
        assert [r.chunk.chunk_id for r in reranked] == [c.chunk.chunk_id for c in cands]
