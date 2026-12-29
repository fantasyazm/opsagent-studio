"""外部 API 向量编码器（OpenAI-compatible Embeddings）与通用/DashScope Rerank REST 客户端。"""

from __future__ import annotations

import contextlib
import math
import time
from typing import Any

import httpx
import numpy as np

from opsagent.config import DASHSCOPE_RERANK_URL, Settings

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class BackendConfigError(ValueError):
    """后端配置非法或缺失必要 API Key（禁止静默回退）。"""


class EmbeddingAPIError(RuntimeError):
    """Embedding REST API 调用或响应格式校验失败。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class EmbeddingDimensionError(ValueError):
    """向量维度不匹配或索引维度发生变更，需要重建索引。"""


class RerankAPIError(RuntimeError):
    """Rerank REST API 调用或响应格式校验失败。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def build_dimension_rebuild_hint(
    *,
    expected_dim: int | None,
    actual_dim: int | None,
    reason: str = "向量维度不匹配",
) -> str:
    """构造清晰的中文维度变更与索引重建操作提示。"""
    dim_part = ""
    if expected_dim is not None and actual_dim is not None:
        dim_part = f"（当前索引/期望维度={expected_dim}，实际输出维度={actual_dim}）"
    return (
        f"{reason}{dim_part}。"
        "若已更换 EMBEDDING_BACKEND、EMBEDDING_MODEL 或 EMBEDDING_DIMENSIONS，"
        "请重建向量索引：调用 pipeline.build_index(force=True) 或 POST /api/v1/rag/ingest（force=true）。"
    )


def _extract_error_brief(response: httpx.Response) -> str:
    """从错误响应体提取简短错误摘要（避免透传过长正文或敏感头信息）。"""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            err = payload.get("error")
            if isinstance(err, dict):
                msg = err.get("message") or err.get("code") or str(err)
                return str(msg)[:200]
            msg = payload.get("message") or payload.get("detail") or payload.get("code")
            if msg:
                return str(msg)[:200]
    except Exception:  # noqa: BLE001
        pass
    return (response.text or "").strip()[:200] or f"HTTP {response.status_code}"


class ApiDenseEncoder:
    """OpenAI 兼容 Embeddings REST 客户端（支持批量分片、重试、超时、维度与格式校验）。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str = "text-embedding-v3",
        dimensions: int | None = None,
        batch_size: int = 10,
        timeout_sec: float = 20.0,
        max_retries: int = 2,
        retry_backoff_sec: float = 0.4,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise BackendConfigError(
                "EMBEDDING_BACKEND='api' 缺少有效 API Key（请配置 EMBEDDING_API_KEY、"
                "OPENAI_API_KEY 或 DASHSCOPE_API_KEY），禁止静默回退到 local。"
            )
        clean_base = (base_url or "").strip().rstrip("/")
        if not clean_base:
            raise BackendConfigError("EMBEDDING_BACKEND='api' 缺少有效的 EMBEDDING_BASE_URL / OPENAI_BASE_URL。")

        self.api_key = clean_key
        self.endpoint = clean_base if clean_base.endswith("/embeddings") else f"{clean_base}/embeddings"
        self.model = model.strip() or "text-embedding-v3"
        self.expected_dimensions = dimensions
        self.dim: int | None = dimensions
        self.batch_size = max(1, int(batch_size))
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=self.timeout_sec, transport=transport)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> ApiDenseEncoder:
        return cls(
            api_key=settings.effective_embedding_api_key(),
            base_url=settings.effective_embedding_base_url(),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            batch_size=settings.embedding_batch_size,
            timeout_sec=settings.embedding_timeout_sec,
            max_retries=settings.embedding_max_retries,
            http_client=http_client,
            transport=transport,
        )

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()

    def fit(self, corpus_texts: list[str]) -> None:  # noqa: ARG002
        """保持与 LocalDenseEncoder 接口一致（远程 API 模型无需本地拟合 IDF）。"""
        return

    def _post_batch(self, batch: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.model,
            "input": batch,
            "encoding_format": "float",
        }
        if self.expected_dimensions is not None:
            payload["dimensions"] = self.expected_dimensions

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_sec,
                )
            except httpx.TimeoutException as exc:
                last_exc = EmbeddingAPIError(
                    f"Embedding API 请求超时（>{self.timeout_sec:.2f}s）"
                )
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = EmbeddingAPIError(f"Embedding API 网络异常: {type(exc).__name__}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise last_exc from exc

            if resp.status_code == 200:
                return self._parse_and_validate_response(resp, expected_count=len(batch))

            brief = _extract_error_brief(resp)
            err = EmbeddingAPIError(
                f"Embedding API 返回 HTTP {resp.status_code}: {brief}",
                status_code=resp.status_code,
            )
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                last_exc = err
                time.sleep(self.retry_backoff_sec * (2**attempt))
                continue
            raise err

        assert last_exc is not None
        raise last_exc

    def _parse_and_validate_response(
        self,
        response: httpx.Response,
        *,
        expected_count: int,
    ) -> list[list[float]]:
        try:
            body = response.json()
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingAPIError("Embedding API 响应不是合法 JSON。") from exc

        if not isinstance(body, dict) or not isinstance(body.get("data"), list):
            raise EmbeddingAPIError("Embedding API 响应缺少合法的 `data` 数组字段。")

        raw_items = body["data"]
        if len(raw_items) != expected_count:
            raise EmbeddingAPIError(
                f"Embedding API 返回向量条数不匹配：期望 {expected_count} 条，实际 {len(raw_items)} 条。"
            )

        # 按 OpenAI 规范支持 index 重排并校验索引完整
        ordered: list[dict[str, Any] | None] = [None] * expected_count
        has_all_indices = all(isinstance(it, dict) and isinstance(it.get("index"), int) for it in raw_items)
        if has_all_indices:
            for it in raw_items:
                idx = int(it["index"])
                if idx < 0 or idx >= expected_count or ordered[idx] is not None:
                    raise EmbeddingAPIError(f"Embedding API 返回非法或重复的 index={idx}。")
                ordered[idx] = it
        else:
            for idx, it in enumerate(raw_items):
                if not isinstance(it, dict):
                    raise EmbeddingAPIError("Embedding API `data` 元素必须为对象。")
                ordered[idx] = it

        vectors: list[list[float]] = []
        for idx, item in enumerate(ordered):
            assert item is not None
            emb = item.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise EmbeddingAPIError(f"Embedding API 第 {idx} 条缺少非空 `embedding` 向量。")
            parsed_vec: list[float] = []
            for v in emb:
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(float(v)):
                    raise EmbeddingAPIError(f"Embedding API 第 {idx} 条向量包含非有限数值。")
                parsed_vec.append(float(v))

            actual_dim = len(parsed_vec)
            if self.expected_dimensions is not None and actual_dim != self.expected_dimensions:
                raise EmbeddingDimensionError(
                    build_dimension_rebuild_hint(
                        expected_dim=self.expected_dimensions,
                        actual_dim=actual_dim,
                        reason="Embedding API 返回维度与配置 EMBEDDING_DIMENSIONS 不一致",
                    )
                )
            if self.dim is None:
                self.dim = actual_dim
            elif actual_dim != self.dim:
                raise EmbeddingDimensionError(
                    build_dimension_rebuild_hint(
                        expected_dim=self.dim,
                        actual_dim=actual_dim,
                        reason="Embedding API 批次间/查询间返回向量维度不一致",
                    )
                )
            vectors.append(parsed_vec)

        return vectors

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        """分片请求 Embeddings API，校验维度并执行 L2 归一化。"""
        if not texts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)

        all_vecs: list[list[float]] = []
        # 将空串替换为单空格避免上游 API 拒绝空输入
        sanitized = [t if (t and t.strip()) else " " for t in texts]
        for start in range(0, len(sanitized), self.batch_size):
            batch = sanitized[start : start + self.batch_size]
            all_vecs.extend(self._post_batch(batch))

        matrix = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe_norms = np.where(norms > 1e-8, norms, 1.0)
        return (matrix / safe_norms).astype(np.float32)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]


class ApiRerankClient:
    """通用（Cohere/Jina/vLLM/TEI `/rerank`）与 DashScope Text Rerank REST 客户端。"""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = DASHSCOPE_RERANK_URL,
        model: str = "gte-rerank-v2",
        api_format: str = "auto",
        timeout_sec: float = 1.5,
        max_retries: int = 1,
        retry_backoff_sec: float = 0.25,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        clean_key = (api_key or "").strip()
        if not clean_key:
            raise BackendConfigError(
                "RERANK_BACKEND='api' 缺少有效 API Key（请配置 RERANK_API_KEY、"
                "OPENAI_API_KEY 或 DASHSCOPE_API_KEY），禁止静默回退到 local。"
            )
        clean_url = (base_url or "").strip().rstrip("/")
        if not clean_url:
            raise BackendConfigError("RERANK_BACKEND='api' 缺少有效的 RERANK_BASE_URL。")

        fmt = (api_format or "auto").strip().lower()
        if fmt not in {"auto", "dashscope", "standard"}:
            raise BackendConfigError(
                f"RERANK_API_FORMAT 仅支持 'auto'、'dashscope' 或 'standard'，不支持 '{api_format}'。"
            )
        if fmt == "auto":
            is_dashscope = (
                "dashscope.aliyuncs.com" in clean_url.lower()
                and "/services/rerank/" in clean_url.lower()
            )
            self.api_format = "dashscope" if is_dashscope else "standard"
        else:
            self.api_format = fmt

        if self.api_format == "standard" and not clean_url.endswith("/rerank"):
            self.endpoint = f"{clean_url}/rerank"
        else:
            self.endpoint = clean_url

        self.api_key = clean_key
        self.model = model.strip() or "gte-rerank-v2"
        self.timeout_sec = max(0.05, float(timeout_sec))
        self.max_retries = max(0, int(max_retries))
        self.retry_backoff_sec = max(0.0, float(retry_backoff_sec))

        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=self.timeout_sec, transport=transport)

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        http_client: httpx.Client | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> ApiRerankClient:
        return cls(
            api_key=settings.effective_rerank_api_key(),
            base_url=settings.effective_rerank_base_url(),
            model=settings.rerank_model,
            api_format=settings.rerank_api_format,
            timeout_sec=settings.rerank_timeout_sec,
            max_retries=settings.rerank_max_retries,
            http_client=http_client,
            transport=transport,
        )

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            with contextlib.suppress(Exception):
                self._client.close()

    def _build_payload(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> dict[str, Any]:
        if self.api_format == "dashscope":
            return {
                "model": self.model,
                "input": {
                    "query": query,
                    "documents": documents,
                },
                "parameters": {
                    "return_documents": False,
                    "top_n": top_n,
                },
            }
        return {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
            "return_documents": False,
        }

    def _parse_and_validate_response(
        self,
        response: httpx.Response,
        *,
        doc_count: int,
    ) -> list[tuple[int, float]]:
        try:
            body = response.json()
        except Exception as exc:  # noqa: BLE001
            raise RerankAPIError("Rerank API 响应不是合法 JSON。") from exc

        if not isinstance(body, dict):
            raise RerankAPIError("Rerank API 响应体必须为 JSON 对象。")

        raw_results: Any = None
        if self.api_format == "dashscope":
            output = body.get("output")
            if isinstance(output, dict) and isinstance(output.get("results"), list):
                raw_results = output["results"]
        if raw_results is None and isinstance(body.get("results"), list):
            raw_results = body["results"]
        if raw_results is None and isinstance(body.get("data"), list):
            raw_results = body["data"]

        if not isinstance(raw_results, list):
            raise RerankAPIError("Rerank API 响应缺少合法的 `results` 列表字段。")

        best_by_idx: dict[int, float] = {}
        for item in raw_results:
            if not isinstance(item, dict):
                raise RerankAPIError("Rerank API 结果项必须为对象。")
            idx = item.get("index")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0 or idx >= doc_count:
                raise RerankAPIError(f"Rerank API 返回越界或非法索引 index={idx}（文档数={doc_count}）。")

            raw_score = item.get("relevance_score", item.get("score"))
            if (
                not isinstance(raw_score, (int, float))
                or isinstance(raw_score, bool)
                or not math.isfinite(float(raw_score))
            ):
                raise RerankAPIError(f"Rerank API 索引 {idx} 缺少合法数值分数。")

            score = round(min(1.0, max(0.0, float(raw_score))), 4)
            if idx not in best_by_idx or score > best_by_idx[idx]:
                best_by_idx[idx] = score

        ranked = sorted(best_by_idx.items(), key=lambda kv: kv[1], reverse=True)
        return ranked

    def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int | None = None,
        timeout_sec: float | None = None,
    ) -> list[tuple[int, float]]:
        """调用远端 Rerank API，返回按相关性降序排列的 `(doc_index, score)` 列表。"""
        if not documents:
            return []

        eff_top_n = min(len(documents), max(1, int(top_n or len(documents))))
        eff_timeout = max(0.05, float(self.timeout_sec if timeout_sec is None else timeout_sec))
        sanitized_docs = [(d[:2000] if d and d.strip() else " ") for d in documents]
        payload = self._build_payload(query, sanitized_docs, top_n=eff_top_n)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._client.post(
                    self.endpoint,
                    headers=headers,
                    json=payload,
                    timeout=eff_timeout,
                )
            except httpx.TimeoutException as exc:
                last_exc = RerankAPIError(f"Rerank API 请求超时（>{eff_timeout:.2f}s）")
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise last_exc from exc
            except httpx.HTTPError as exc:
                last_exc = RerankAPIError(f"Rerank API 网络异常: {type(exc).__name__}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_sec * (2**attempt))
                    continue
                raise last_exc from exc

            if resp.status_code == 200:
                return self._parse_and_validate_response(resp, doc_count=len(documents))

            brief = _extract_error_brief(resp)
            err = RerankAPIError(
                f"Rerank API 返回 HTTP {resp.status_code}: {brief}",
                status_code=resp.status_code,
            )
            if resp.status_code in RETRYABLE_STATUS_CODES and attempt < self.max_retries:
                last_exc = err
                time.sleep(self.retry_backoff_sec * (2**attempt))
                continue
            raise err

        assert last_exc is not None
        raise last_exc
