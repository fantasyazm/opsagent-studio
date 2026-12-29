"""混合检索与重排引擎：BM25(jieba) + Dense(NumPy/API) + RRF 融合 + 超时优雅降级 Rerank。"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import DocumentChunk, RetrievedChunk
from opsagent.rag_engine.backends import (
    ApiDenseEncoder,
    ApiRerankClient,
    BackendConfigError,
    EmbeddingDimensionError,
    build_dimension_rebuild_hint,
)

TECH_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-\.]{1,}|ERR[-_][A-Z0-9]+|\b\d{2,5}(?:ms|MB|GB|Gi|Ki|s|us|%)?\b")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]+")

STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "或", "及", "对", "将", "把", "为", "被",
    "有", "中", "上", "下", "等", "请问", "一下", "什么", "如何", "怎么", "多少",
    "哪些", "是否", "应该", "需要", "可以", "这个", "那个", "一个", "以及",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """中英文混合运维分词：完整保留错误码、参数名与中文词汇。"""
    tokens: list[str] = []
    for match in TECH_TOKEN_RE.findall(text):
        low = match.lower()
        tokens.append(low)
        # 对带点号/下划线/短横线的参数名追加子词切分（如 max.poll.records -> max, poll, records）
        for sub in re.split(r"[\.\-_]+", low):
            if len(sub) >= 2 and sub != low:
                tokens.append(sub)
    for tok in jieba.lcut(text):
        t = tok.strip().lower()
        if len(t) < 2 or t in STOPWORDS or re.fullmatch(r"[\W_]+", t):
            continue
        tokens.append(t)
    return tokens


class LocalDenseEncoder:
    """零外部重依赖的本地确定性稠密向量编码器（IDF 加权多粒度哈希投影 + L2 归一化）。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.idf: dict[str, float] = {}
        self._fitted = False

    def _extract_features(self, text: str) -> list[str]:
        feats: list[str] = []
        # 1) 完整词与技术符号
        for tok in tokenize_for_bm25(text):
            feats.append(f"w:{tok}")
        # 2) 中文字符 2-gram（增强同义表述和局部语义匹配）
        for seg in CJK_CHAR_RE.findall(text):
            for i in range(len(seg) - 1):
                feats.append(f"bg:{seg[i:i+2]}")
        # 3) 英文技术词 3-gram
        for eng in re.findall(r"[A-Za-z0-9]{3,}", text.lower()):
            if len(eng) <= 12:
                feats.append(f"e:{eng}")
            for i in range(max(0, len(eng) - 2)):
                feats.append(f"eg:{eng[i:i+3]}")
        return feats

    def fit(self, corpus_texts: list[str]) -> None:
        doc_count = max(1, len(corpus_texts))
        df: dict[str, int] = {}
        for txt in corpus_texts:
            for feat in set(self._extract_features(txt)):
                df[feat] = df.get(feat, 0) + 1
        self.idf = {
            feat: math.log((doc_count + 1.0) / (cnt + 1.0)) + 1.0
            for feat, cnt in df.items()
        }
        self._fitted = True

    def encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        feats = self._extract_features(text)
        if not feats:
            return vec
        counts: dict[str, int] = {}
        for f in feats:
            counts[f] = counts.get(f, 0) + 1
        for feat, cnt in counts.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            tf = 1.0 + math.log(cnt)
            weight = tf * self.idf.get(feat, 1.8)
            # 词级特征权重高于字符 n-gram
            if feat.startswith("w:"):
                weight *= 1.45
            vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.encode_one(t) for t in texts])


def _shutdown_executor_quietly(executor: ThreadPoolExecutor | None) -> None:
    if executor is None:
        return
    with contextlib.suppress(Exception):
        executor.shutdown(wait=False, cancel_futures=True)


class HybridRetriever:
    """支持纯 Dense 基线、BM25+Dense+RRF 混合检索、以及带超时优雅降级的语义重排器。"""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        settings: Settings | None = None,
        custom_rerank_fn: Callable[[str, list[RetrievedChunk]], list[RetrievedChunk]] | None = None,
        encoder: LocalDenseEncoder | ApiDenseEncoder | None = None,
        rerank_client: ApiRerankClient | None = None,
        precomputed_embeddings: np.ndarray | None = None,
        rerank_max_workers: int = 2,
    ) -> None:
        self.settings = settings or get_settings()
        emb_backend = (self.settings.embedding_backend or "").strip().lower()
        rr_backend = (self.settings.rerank_backend or "").strip().lower()
        if emb_backend not in {"local", "api"}:
            raise BackendConfigError(
                f"HybridRetriever 仅支持 EMBEDDING_BACKEND='local' 或 'api'，不支持 '{self.settings.embedding_backend}'。"
            )
        if rr_backend not in {"local", "api"}:
            raise BackendConfigError(
                f"HybridRetriever 仅支持 RERANK_BACKEND='local' 或 'api'，不支持 '{self.settings.rerank_backend}'。"
            )
        self._embedding_backend = emb_backend
        self._rerank_backend = rr_backend
        self.chunks = chunks
        self.custom_rerank_fn = custom_rerank_fn
        self._rerank_max_workers = max(1, int(rerank_max_workers))
        self._executor_lock = threading.Lock()
        self._closed = False
        self._rerank_executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=self._rerank_max_workers,
            thread_name_prefix="opsagent-rerank",
        )
        self._finalizer = weakref.finalize(
            self, _shutdown_executor_quietly, self._rerank_executor
        )

        self._tokenized_corpus = [tokenize_for_bm25(f"{c.section} {c.content}") for c in chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None

        if encoder is not None:
            self._encoder: LocalDenseEncoder | ApiDenseEncoder = encoder
        elif emb_backend == "api":
            self._encoder = ApiDenseEncoder.from_settings(self.settings)
        else:
            self._encoder = LocalDenseEncoder(dim=512)

        if rerank_client is not None:
            self._rerank_client: ApiRerankClient | None = rerank_client
        elif rr_backend == "api" and custom_rerank_fn is None:
            self._rerank_client = ApiRerankClient.from_settings(self.settings)
        else:
            self._rerank_client = None

        dense_texts = [f"{c.section}\n{c.content}" for c in chunks]
        if precomputed_embeddings is not None:
            matrix = np.asarray(precomputed_embeddings, dtype=np.float32)
            if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
                raise EmbeddingDimensionError(
                    build_dimension_rebuild_hint(
                        expected_dim=self.settings.embedding_dimensions,
                        actual_dim=int(matrix.shape[1]) if matrix.ndim == 2 else None,
                        reason=f"缓存向量矩阵形状异常（期望行数={len(chunks)}，实际形状={matrix.shape}）",
                    )
                )
            expected_dim = self.settings.embedding_dimensions
            if expected_dim is not None and matrix.shape[1] != expected_dim:
                raise EmbeddingDimensionError(
                    build_dimension_rebuild_hint(
                        expected_dim=expected_dim,
                        actual_dim=int(matrix.shape[1]),
                        reason="缓存向量索引维度与当前 EMBEDDING_DIMENSIONS 不一致",
                    )
                )
            self._dense_matrix = matrix
            if isinstance(self._encoder, ApiDenseEncoder) and matrix.shape[1] > 0:
                self._encoder.dim = int(matrix.shape[1])
            elif isinstance(self._encoder, LocalDenseEncoder):
                self._encoder.fit(dense_texts)
        else:
            self._encoder.fit(dense_texts)
            self._dense_matrix = self._encoder.encode_batch(dense_texts)

    @property
    def embedding_dim(self) -> int:
        if self._dense_matrix.ndim == 2 and self._dense_matrix.shape[1] > 0:
            return int(self._dense_matrix.shape[1])
        return int(self._encoder.dim or 0)

    @property
    def dense_matrix(self) -> np.ndarray:
        return self._dense_matrix

    def _validate_query_vector_dim(self, q_vec: np.ndarray) -> None:
        if self._dense_matrix.ndim == 2 and self._dense_matrix.shape[0] > 0:
            idx_dim = int(self._dense_matrix.shape[1])
            q_dim = int(q_vec.shape[0])
            if q_dim != idx_dim:
                raise EmbeddingDimensionError(
                    build_dimension_rebuild_hint(
                        expected_dim=idx_dim,
                        actual_dim=q_dim,
                        reason="查询向量与当前索引向量维度不匹配",
                    )
                )

    def _get_rerank_executor(self) -> ThreadPoolExecutor:
        """获取或按需重建实例级复用线程池，避免每次查询新建线程池造成泄漏。"""
        with self._executor_lock:
            if self._rerank_executor is None or self._closed:
                self._rerank_executor = ThreadPoolExecutor(
                    max_workers=self._rerank_max_workers,
                    thread_name_prefix="opsagent-rerank",
                )
                self._closed = False
                self._finalizer = weakref.finalize(
                    self, _shutdown_executor_quietly, self._rerank_executor
                )
            return self._rerank_executor

    def close(self) -> None:
        """显式回收实例级重排线程池与外部 API HTTP 连接池。"""
        with self._executor_lock:
            if self._rerank_executor is not None:
                _shutdown_executor_quietly(self._rerank_executor)
                self._rerank_executor = None
            self._closed = True
            if self._finalizer.alive:
                self._finalizer.detach()
        close_enc = getattr(self._encoder, "close", None)
        if callable(close_enc):
            with contextlib.suppress(Exception):
                close_enc()
        if self._rerank_client is not None:
            with contextlib.suppress(Exception):
                self._rerank_client.close()

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def search_dense_only(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """仅使用 Dense 向量余弦相似度召回（Baseline 1）。"""
        if not self.chunks:
            return []
        q_vec = self._encoder.encode_one(query)
        self._validate_query_vector_dim(q_vec)
        sims = self._dense_matrix @ q_vec
        order = np.argsort(-sims)[:top_k]
        results: list[RetrievedChunk] = []
        for rank_idx, doc_idx in enumerate(order, start=1):
            score = float(max(0.0, sims[int(doc_idx)]))
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[int(doc_idx)],
                    bm25_score=0.0,
                    dense_score=round(score, 4),
                    rrf_score=round(score, 4),
                    rerank_score=round(score, 4),
                    rank=rank_idx,
                )
            )
        return results

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievedChunk]:
        """BM25 + Dense 双路召回并用 RRF (k=60) 融合。"""
        if not self.chunks or self._bm25 is None:
            return []

        k_rrf = self.settings.rrf_k
        pool_k = min(len(self.chunks), max(candidate_k, top_k * 3))

        # 1) BM25 稀疏检索
        q_tokens = tokenize_for_bm25(query)
        bm25_scores = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32) if q_tokens else np.zeros(len(self.chunks), dtype=np.float32)
        bm25_order = np.argsort(-bm25_scores)[:pool_k]
        bm25_rank_map = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1) if bm25_scores[int(idx)] > 0}

        # 2) Dense 向量检索
        q_vec = self._encoder.encode_one(query)
        self._validate_query_vector_dim(q_vec)
        dense_scores = self._dense_matrix @ q_vec
        dense_order = np.argsort(-dense_scores)[:pool_k]
        dense_rank_map = {int(idx): rank for rank, idx in enumerate(dense_order, start=1) if dense_scores[int(idx)] > 0}

        # 3) RRF 融合
        candidate_indices = set(bm25_rank_map.keys()) | set(dense_rank_map.keys())
        if not candidate_indices:
            candidate_indices = {int(i) for i in dense_order[:top_k]}

        fused: list[tuple[float, int]] = []
        for idx in candidate_indices:
            rrf = 0.0
            if idx in bm25_rank_map:
                rrf += 1.0 / (k_rrf + bm25_rank_map[idx])
            if idx in dense_rank_map:
                rrf += 1.0 / (k_rrf + dense_rank_map[idx])
            fused.append((rrf, idx))

        fused.sort(key=lambda x: x[0], reverse=True)
        top_fused = fused[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, (rrf_val, idx) in enumerate(top_fused, start=1):
            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    bm25_score=round(float(bm25_scores[idx]), 4),
                    dense_score=round(float(max(0.0, dense_scores[idx])), 4),
                    rrf_score=round(float(rrf_val), 6),
                    rerank_score=0.0,
                    rank=rank_idx,
                )
            )
        return results

    def _score_cross_interaction(self, query: str, item: RetrievedChunk) -> float:
        """本地跨交互语义重排打分器（精确错误码/参数匹配 + 词项覆盖率 + 父块/表头支撑 + 双路融合先验）。"""
        q_low = query.lower()
        q_tokens = tokenize_for_bm25(query)
        q_codes = [m.lower() for m in TECH_TOKEN_RE.findall(query)]
        # 过滤纯数字短 token 误伤
        core_codes = [c for c in q_codes if not c.isdigit() or len(c) >= 3]

        child_low = f"{item.chunk.section}\n{item.chunk.content}".lower()
        parent_low = item.chunk.parent_content.lower()

        # 1) 核心技术码/参数精确命中率（以 Child 细粒度块为主，避免同表非目标行靠 Parent 搭便车）
        if core_codes:
            code_hits_child = sum(1 for c in core_codes if c in child_low)
            code_hits_parent = sum(1 for c in core_codes if c in parent_low)
            code_score = 0.92 * (code_hits_child / len(core_codes)) + 0.08 * (code_hits_parent / len(core_codes))
        else:
            code_score = 0.0

        # 2) 词项覆盖率（按词长度加权，避免虚词虚高）
        uniq_tokens = list(dict.fromkeys(q_tokens))
        if uniq_tokens:
            total_w = sum(min(len(t), 8) for t in uniq_tokens)
            hit_w_child = sum(min(len(t), 8) for t in uniq_tokens if t in child_low)
            hit_w_parent = sum(min(len(t), 8) for t in uniq_tokens if t in parent_low)
            lex_score = 0.88 * (hit_w_child / total_w) + 0.12 * (hit_w_parent / total_w)
        else:
            lex_score = 0.0

        # 3) 表格与查询意图的对齐加权（仅在子块确实命中核心词时给予加权）
        table_bonus = 0.0
        if item.chunk.is_table and (code_score > 0.3 or lex_score > 0.35):
            if any(kw in q_low for kw in ("表", "错误码", "err-", "推荐值", "阈值", "参数", "级别", "重试", "处置", "策略", "超时", "基线")):
                table_bonus += 0.06
            if item.chunk.metadata.get("merged_crosspage"):
                table_bonus += 0.02

        # 4) 归一化 BM25、Dense 与 RRF 先验
        bm25_norm = 1.0 - math.exp(-max(0.0, item.bm25_score) / 6.0)
        dense_norm = min(1.0, max(0.0, item.dense_score) * 1.45)
        rrf_norm = min(1.0, max(0.0, item.rrf_score) * (self.settings.rrf_k / 2.0))

        if core_codes:
            raw = 0.38 * code_score + 0.24 * lex_score + 0.14 * dense_norm + 0.10 * bm25_norm + 0.14 * rrf_norm + table_bonus
        else:
            raw = 0.40 * lex_score + 0.24 * dense_norm + 0.18 * bm25_norm + 0.18 * rrf_norm + table_bonus

        return round(min(1.0, max(0.0, raw)), 4)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
        timeout_sec: float | None = None,
        simulate_timeout: bool = False,
        simulate_error: bool = False,
    ) -> tuple[list[RetrievedChunk], bool, str | None]:
        """执行语义重排（含同父块多样性控制）；若超时或异常则自动优雅降级为 RRF 顺序并返回 degraded=True。"""
        if not candidates:
            return [], False, None

        eff_timeout = self.settings.rerank_timeout_sec if timeout_sec is None else timeout_sec

        def _run() -> list[RetrievedChunk]:
            if simulate_error:
                raise RuntimeError("rerank_service_unavailable")
            if simulate_timeout:
                time.sleep(eff_timeout + 0.25)
            if self.custom_rerank_fn is not None:
                return self.custom_rerank_fn(query, candidates)

            rescored: list[RetrievedChunk] = []
            if self._rerank_backend == "api":
                if self._rerank_client is None:
                    raise BackendConfigError("RERANK_BACKEND='api' 未初始化有效 Rerank 客户端。")
                docs = [f"{item.chunk.section}\n{item.chunk.content}" for item in candidates]
                ranked_pairs = self._rerank_client.rerank(
                    query,
                    docs,
                    top_n=len(candidates),
                    timeout_sec=eff_timeout,
                )
                seen_idx: set[int] = set()
                for idx, score in ranked_pairs:
                    seen_idx.add(idx)
                    rescored.append(candidates[idx].model_copy(update={"rerank_score": score}))
                for idx, item in enumerate(candidates):
                    if idx not in seen_idx:
                        rescored.append(item.model_copy(update={"rerank_score": 0.0}))
            else:
                for item in candidates:
                    score = self._score_cross_interaction(query, item)
                    rescored.append(item.model_copy(update={"rerank_score": score}))
                rescored.sort(key=lambda x: (x.rerank_score, x.rrf_score), reverse=True)

            # 同父块多样性去重：单父块最多占 Top-K 中的 2 席，确保多跳题能同时召回互补文档
            selected: list[RetrievedChunk] = []
            parent_counts: dict[str, int] = {}
            overflow: list[RetrievedChunk] = []
            for r in rescored:
                pid = r.chunk.parent_id
                if parent_counts.get(pid, 0) < 2:
                    selected.append(r)
                    parent_counts[pid] = parent_counts.get(pid, 0) + 1
                else:
                    overflow.append(r)
                if len(selected) >= top_k:
                    break
            if len(selected) < top_k:
                selected.extend(overflow[: top_k - len(selected)])
            return [r.model_copy(update={"rank": i}) for i, r in enumerate(selected[:top_k], start=1)]

        executor = self._get_rerank_executor()
        future = executor.submit(_run)
        try:
            reranked = future.result(timeout=max(0.01, eff_timeout))
            return reranked, False, None
        except FuturesTimeoutError:
            future.cancel()
            degraded_list = self._fallback_to_rrf(candidates, top_k=top_k)
            return degraded_list, True, f"rerank_timeout_after_{eff_timeout:.2f}s"
        except Exception as exc:  # noqa: BLE001
            degraded_list = self._fallback_to_rrf(candidates, top_k=top_k)
            return degraded_list, True, f"rerank_error:{type(exc).__name__}"

    def _fallback_to_rrf(self, candidates: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """降级保留 RRF 排序，并给出基于 Dense/BM25 的保守置信度估计。"""
        fallback: list[RetrievedChunk] = []
        for idx, item in enumerate(candidates[:top_k], start=1):
            est_score = round(
                min(0.85, max(item.dense_score * 1.15, (1.0 - math.exp(-item.bm25_score / 8.0)) * 0.7)),
                4,
            )
            fallback.append(item.model_copy(update={"rerank_score": est_score, "rank": idx}))
        return fallback
