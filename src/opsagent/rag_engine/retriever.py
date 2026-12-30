"""混合检索与重排引擎：BM25(jieba) + Dense(NumPy/API) + RRF 融合 + 超时优雅降级 Rerank。"""

from __future__ import annotations

import contextlib
import hashlib
import math
import re
import threading
import time
import weakref
from collections import Counter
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
_SUBTOKEN_SPLIT_RE = re.compile(r"[\.\-_]+")
_NON_WORD_RE = re.compile(r"[\W_]+")
_ENG_WORD_RE = re.compile(r"[A-Za-z0-9]{3,}")
_TABLE_INTENT_KEYWORDS: tuple[str, ...] = (
    "表", "错误码", "err-", "推荐值", "阈值", "参数", "级别", "重试", "处置", "策略", "超时", "基线",
)

STOPWORDS: frozenset[str] = frozenset({
    "的", "了", "是", "在", "和", "与", "或", "及", "对", "将", "把", "为", "被",
    "有", "中", "上", "下", "等", "请问", "一下", "什么", "如何", "怎么", "多少",
    "哪些", "是否", "应该", "需要", "可以", "这个", "那个", "一个", "以及",
})


def tokenize_for_bm25(text: str) -> list[str]:
    """中英文混合运维分词：完整保留错误码、参数名与中文词汇。"""
    tokens: list[str] = []
    append = tokens.append
    for match in TECH_TOKEN_RE.findall(text):
        low = match.lower()
        append(low)
        # 对带点号/下划线/短横线的参数名追加子词切分（如 max.poll.records -> max, poll, records）
        for sub in _SUBTOKEN_SPLIT_RE.split(low):
            if len(sub) >= 2 and sub != low:
                append(sub)
    for tok in jieba.lcut(text):
        t = tok.strip().lower()
        if len(t) < 2 or t in STOPWORDS or _NON_WORD_RE.fullmatch(t):
            continue
        append(t)
    return tokens


class LocalDenseEncoder:
    """零外部重依赖的本地确定性稠密向量编码器（IDF 加权多粒度哈希投影 + L2 归一化）。"""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.idf: dict[str, float] = {}
        self._proj: dict[str, tuple[int, float, float]] = {}
        self._fitted = False

    def _extract_features(
        self,
        text: str,
        *,
        pretokenized: list[str] | None = None,
    ) -> list[str]:
        toks = tokenize_for_bm25(text) if pretokenized is None else pretokenized
        feats: list[str] = [f"w:{tok}" for tok in toks]
        append = feats.append
        # 2) 中文字符 2-gram（增强同义表述和局部语义匹配）
        for seg in CJK_CHAR_RE.findall(text):
            for i in range(len(seg) - 1):
                append(f"bg:{seg[i:i+2]}")
        # 3) 英文技术词 3-gram
        for eng in _ENG_WORD_RE.findall(text.lower()):
            elen = len(eng)
            if elen <= 12:
                append(f"e:{eng}")
            for i in range(elen - 2):
                append(f"eg:{eng[i:i+3]}")
        return feats

    def _build_projections(self) -> None:
        dim = self.dim
        proj: dict[str, tuple[int, float, float]] = {}
        for feat, idf_val in self.idf.items():
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            proj[feat] = (idx, sign, idf_val * 1.45 if feat.startswith("w:") else idf_val)
        self._proj = proj

    def _fit_from_features(self, features_list: list[list[str]]) -> None:
        doc_count = max(1, len(features_list))
        df: dict[str, int] = {}
        for feats in features_list:
            for feat in set(feats):
                df[feat] = df.get(feat, 0) + 1
        self.idf = {
            feat: math.log((doc_count + 1.0) / (cnt + 1.0)) + 1.0
            for feat, cnt in df.items()
        }
        self._build_projections()
        self._fitted = True

    def fit(
        self,
        corpus_texts: list[str],
        *,
        pretokenized_list: list[list[str]] | None = None,
    ) -> None:
        if pretokenized_list is not None and len(pretokenized_list) == len(corpus_texts):
            features_list = [
                self._extract_features(txt, pretokenized=toks)
                for txt, toks in zip(corpus_texts, pretokenized_list, strict=True)
            ]
        else:
            features_list = [self._extract_features(txt) for txt in corpus_texts]
        self._fit_from_features(features_list)

    def _encode_features(self, feats: list[str]) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not feats:
            return vec
        counts = Counter(feats)
        proj = self._proj
        dim = self.dim
        log = math.log
        for feat, cnt in counts.items():
            tf = 1.0 + log(cnt)
            cached = proj.get(feat)
            if cached is not None:
                idx, sign, idf_scaled = cached
                vec[idx] += sign * (tf * idf_scaled)
            else:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                weight = tf * 1.8
                if feat.startswith("w:"):
                    weight *= 1.45
                vec[idx] += sign * weight
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def encode_one(
        self,
        text: str,
        *,
        pretokenized: list[str] | None = None,
    ) -> np.ndarray:
        return self._encode_features(self._extract_features(text, pretokenized=pretokenized))

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self.encode_one(t) for t in texts])

    def fit_transform(
        self,
        corpus_texts: list[str],
        *,
        pretokenized_list: list[list[str]] | None = None,
    ) -> np.ndarray:
        """一次提取特征同时完成 IDF 拟合与批量向量编码，避免建索引阶段重复分词。"""
        if not corpus_texts:
            self._fit_from_features([])
            return np.zeros((0, self.dim), dtype=np.float32)
        if pretokenized_list is not None and len(pretokenized_list) == len(corpus_texts):
            features_list = [
                self._extract_features(txt, pretokenized=toks)
                for txt, toks in zip(corpus_texts, pretokenized_list, strict=True)
            ]
        else:
            features_list = [self._extract_features(txt) for txt in corpus_texts]
        self._fit_from_features(features_list)
        return np.vstack([self._encode_features(feats) for feats in features_list])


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

        dense_texts = [f"{c.section}\n{c.content}" for c in chunks]
        self._tokenized_corpus = [tokenize_for_bm25(txt) for txt in dense_texts]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if chunks else None
        self._bm25_postings: dict[str, tuple[np.ndarray, np.ndarray]] = self._build_bm25_postings()
        self._chunk_low_cache: dict[str, tuple[str, str]] = {
            c.chunk_id: (txt.lower(), c.parent_content.lower())
            for c, txt in zip(chunks, dense_texts, strict=True)
        }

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
                self._encoder.fit(dense_texts, pretokenized_list=self._tokenized_corpus)
        elif isinstance(self._encoder, LocalDenseEncoder):
            self._dense_matrix = self._encoder.fit_transform(
                dense_texts, pretokenized_list=self._tokenized_corpus
            )
        else:
            self._encoder.fit(dense_texts)
            self._dense_matrix = self._encoder.encode_batch(dense_texts)

    def _build_bm25_postings(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """将 BM25Okapi 预计算为倒排表（数学等价于 BM25Okapi.get_scores，避免查询期全语料扫描）。"""
        if self._bm25 is None:
            return {}
        k1 = self._bm25.k1
        b = self._bm25.b
        avgdl = self._bm25.avgdl
        doc_len = self._bm25.doc_len
        idf_map = self._bm25.idf
        acc: dict[str, tuple[list[int], list[float]]] = {}
        for doc_idx, freqs in enumerate(self._bm25.doc_freqs):
            dl_norm = k1 * (1.0 - b + b * doc_len[doc_idx] / avgdl)
            for term, freq in freqs.items():
                idf_val = idf_map.get(term)
                if not idf_val:
                    continue
                weight = idf_val * (freq * (k1 + 1.0) / (freq + dl_norm))
                pair = acc.get(term)
                if pair is None:
                    acc[term] = ([doc_idx], [weight])
                else:
                    pair[0].append(doc_idx)
                    pair[1].append(weight)
        return {
            term: (np.asarray(idxs, dtype=np.intp), np.asarray(wts, dtype=np.float64))
            for term, (idxs, wts) in acc.items()
        }

    def _bm25_scores_fast(self, q_tokens: list[str]) -> np.ndarray:
        n_docs = len(self.chunks)
        if not q_tokens or not self._bm25_postings:
            return np.zeros(n_docs, dtype=np.float32)
        scores = np.zeros(n_docs, dtype=np.float64)
        postings = self._bm25_postings
        for tok in q_tokens:
            posting = postings.get(tok)
            if posting is not None:
                idxs, wts = posting
                scores[idxs] += wts
        return scores.astype(np.float32)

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

        # 1) BM25 稀疏检索（预计算倒排表加速，与 BM25Okapi.get_scores 等价）
        q_tokens = tokenize_for_bm25(query)
        bm25_scores = self._bm25_scores_fast(q_tokens)
        bm25_order = np.argsort(-bm25_scores)[:pool_k]
        bm25_rank_map = {int(idx): rank for rank, idx in enumerate(bm25_order, start=1) if bm25_scores[int(idx)] > 0}

        # 2) Dense 向量检索（本地编码器复用同一份分词结果，避免重复 jieba 分词）
        if isinstance(self._encoder, LocalDenseEncoder):
            q_vec = self._encoder.encode_one(query, pretokenized=q_tokens)
        else:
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

    @staticmethod
    def _prepare_query_signals(
        query: str,
    ) -> tuple[list[str], list[tuple[str, int]], int, bool]:
        """对单次查询预提取跨交互重排所需的技术码、带权词项与表格意图信号，避免逐候选重复分词。"""
        q_low = query.lower()
        q_tokens = tokenize_for_bm25(query)
        q_codes = [m.lower() for m in TECH_TOKEN_RE.findall(query)]
        core_codes = [c for c in q_codes if not c.isdigit() or len(c) >= 3]
        uniq_tokens = list(dict.fromkeys(q_tokens))
        token_weights = [(t, min(len(t), 8)) for t in uniq_tokens]
        total_w = sum(w for _, w in token_weights)
        has_table_intent = any(kw in q_low for kw in _TABLE_INTENT_KEYWORDS)
        return core_codes, token_weights, total_w, has_table_intent

    def _score_cross_interaction(
        self,
        query: str,
        item: RetrievedChunk,
        *,
        query_signals: tuple[list[str], list[tuple[str, int]], int, bool] | None = None,
    ) -> float:
        """本地跨交互语义重排打分器（精确错误码/参数匹配 + 词项覆盖率 + 父块/表头支撑 + 双路融合先验）。"""
        if query_signals is None:
            core_codes, token_weights, total_w, has_table_intent = self._prepare_query_signals(query)
        else:
            core_codes, token_weights, total_w, has_table_intent = query_signals

        cached_low = self._chunk_low_cache.get(item.chunk.chunk_id)
        if cached_low is not None:
            child_low, parent_low = cached_low
        else:
            child_low = f"{item.chunk.section}\n{item.chunk.content}".lower()
            parent_low = item.chunk.parent_content.lower()

        # 1) 核心技术码/参数精确命中率（以 Child 细粒度块为主，避免同表非目标行靠 Parent 搭便车）
        if core_codes:
            inv_codes = 1.0 / len(core_codes)
            code_hits_child = sum(1 for c in core_codes if c in child_low)
            code_hits_parent = sum(1 for c in core_codes if c in parent_low)
            code_score = 0.92 * (code_hits_child * inv_codes) + 0.08 * (code_hits_parent * inv_codes)
        else:
            code_score = 0.0

        # 2) 词项覆盖率（按词长度加权，避免虚词虚高）
        if token_weights:
            hit_w_child = sum(w for t, w in token_weights if t in child_low)
            hit_w_parent = sum(w for t, w in token_weights if t in parent_low)
            lex_score = 0.88 * (hit_w_child / total_w) + 0.12 * (hit_w_parent / total_w)
        else:
            lex_score = 0.0

        # 3) 表格与查询意图的对齐加权（仅在子块确实命中核心词时给予加权）
        table_bonus = 0.0
        if item.chunk.is_table and (code_score > 0.3 or lex_score > 0.35):
            if has_table_intent:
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
                query_signals = self._prepare_query_signals(query)
                for item in candidates:
                    score = self._score_cross_interaction(
                        query, item, query_signals=query_signals
                    )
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

        # 纯本地确定性重排（无超时/故障注入与自定义钩子）同步执行，免去每次跨线程池往返开销
        if (
            self._rerank_backend == "local"
            and self.custom_rerank_fn is None
            and not simulate_timeout
            and not simulate_error
        ):
            try:
                return _run(), False, None
            except Exception as exc:  # noqa: BLE001
                degraded_list = self._fallback_to_rrf(candidates, top_k=top_k)
                return degraded_list, True, f"rerank_error:{type(exc).__name__}"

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
