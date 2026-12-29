"""全局配置管理（Pydantic Settings v2，全相对路径，零硬编码密钥）。"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, computed_field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_CORS_ALLOW_ORIGINS = (
    "http://127.0.0.1:18080,http://localhost:18080,"
    "http://127.0.0.1:8000,http://localhost:8000"
)
DASHSCOPE_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DASHSCOPE_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"


def resolve_project_root(override: str | Path | None = None) -> Path:
    """解析项目根目录：优先 OPSAGENT_PROJECT_ROOT，其次源码仓库根，最后回退 CWD。"""
    if override is not None and str(override).strip():
        return Path(str(override).strip()).expanduser().resolve()
    env_root = os.getenv("OPSAGENT_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    candidate = Path(__file__).resolve().parents[2]
    if (candidate / "data").exists() or (candidate / "pyproject.toml").exists():
        return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = resolve_project_root()


class Settings(BaseSettings):
    """OpsAgent Studio 统一配置。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    def __init__(self, **values: Any) -> None:
        if "_env_file" not in values:
            explicit_root = (
                values.get("OPSAGENT_PROJECT_ROOT")
                or values.get("project_root_override")
            )
            root = resolve_project_root(explicit_root)
            values["_env_file"] = str(root / ".env")
        super().__init__(**values)

    # 项目根目录覆盖（支持跨 CWD / 非可编辑安装运行）
    project_root_override: str = Field(default="", alias="OPSAGENT_PROJECT_ROOT")

    # 运行模式与大模型配置
    llm_mode: Literal["replay", "live"] = Field(default="replay", alias="LLM_MODE")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    dashscope_api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    openai_base_url: str = Field(
        default=DASHSCOPE_COMPAT_BASE_URL,
        alias="OPENAI_BASE_URL",
    )
    llm_model: str = Field(default="qwen-plus", alias="LLM_MODEL")
    llm_fallback_model: str = Field(default="qwen-turbo", alias="LLM_FALLBACK_MODEL")
    llm_timeout_sec: float = Field(default=30.0, alias="LLM_TIMEOUT_SEC")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")

    # API 安全与跨域配置
    cors_allow_origins: str = Field(
        default=DEFAULT_CORS_ALLOW_ORIGINS,
        alias="CORS_ALLOW_ORIGINS",
    )
    opsagent_api_token: str = Field(default="", alias="OPSAGENT_API_TOKEN")

    # 向量与重排配置（支持 local 与 api；非法值或 api 缺 Key 均显式报错，禁止静默回退）
    embedding_backend: str = Field(default="local", alias="EMBEDDING_BACKEND")
    embedding_model: str = Field(default="text-embedding-v3", alias="EMBEDDING_MODEL")
    embedding_base_url: str = Field(default="", alias="EMBEDDING_BASE_URL")
    embedding_api_key: str = Field(default="", alias="EMBEDDING_API_KEY")
    embedding_dimensions: int | None = Field(default=None, ge=1, le=8192, alias="EMBEDDING_DIMENSIONS")
    embedding_batch_size: int = Field(default=10, ge=1, le=2048, alias="EMBEDDING_BATCH_SIZE")
    embedding_timeout_sec: float = Field(default=20.0, gt=0.0, alias="EMBEDDING_TIMEOUT_SEC")
    embedding_max_retries: int = Field(default=2, ge=0, le=5, alias="EMBEDDING_MAX_RETRIES")

    rerank_backend: str = Field(default="local", alias="RERANK_BACKEND")
    rerank_model: str = Field(default="gte-rerank-v2", alias="RERANK_MODEL")
    rerank_base_url: str = Field(default="", alias="RERANK_BASE_URL")
    rerank_api_key: str = Field(default="", alias="RERANK_API_KEY")
    rerank_api_format: Literal["auto", "dashscope", "standard"] = Field(
        default="auto", alias="RERANK_API_FORMAT"
    )
    rerank_timeout_sec: float = Field(default=1.5, gt=0.0, alias="RERANK_TIMEOUT_SEC")
    rerank_max_retries: int = Field(default=1, ge=0, le=5, alias="RERANK_MAX_RETRIES")

    # RAG 护栏与上下文预算
    min_evidence_score: float = Field(default=0.32, alias="MIN_EVIDENCE_SCORE")
    max_context_chars: int = Field(default=4000, alias="MAX_CONTEXT_CHARS")
    rrf_k: int = Field(default=60, alias="RRF_K")

    # Agent 预算与熔断上限（供 M2/M3 复用）
    max_agent_steps: int = Field(default=8, alias="MAX_AGENT_STEPS")
    max_tool_calls: int = Field(default=10, alias="MAX_TOOL_CALLS")
    max_token_budget: int = Field(default=24000, alias="MAX_TOKEN_BUDGET")

    # 可选 LangSmith 追踪开关（无 Key 时保持关闭不报错）
    langchain_tracing_v2: bool = Field(default=False, alias="LANGCHAIN_TRACING_V2")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")
    langchain_project: str = Field(default="opsagent-studio", alias="LANGCHAIN_PROJECT")

    # 相对目录配置
    data_rel_dir: str = Field(default="data", alias="DATA_REL_DIR")
    reports_rel_dir: str = Field(default="reports", alias="REPORTS_REL_DIR")
    docs_rel_dir: str = Field(default="docs", alias="DOCS_REL_DIR")

    @model_validator(mode="after")
    def _validate_supported_backends(self) -> Settings:
        emb = (self.embedding_backend or "").strip().lower()
        rr = (self.rerank_backend or "").strip().lower()
        if emb not in {"local", "api"}:
            raise ValueError(
                f"EMBEDDING_BACKEND 仅支持 'local' 或 'api'，"
                f"不支持 '{self.embedding_backend}'（禁止静默回退）。"
            )
        if rr not in {"local", "api"}:
            raise ValueError(
                f"RERANK_BACKEND 仅支持 'local' 或 'api'，"
                f"不支持 '{self.rerank_backend}'（禁止静默回退）。"
            )
        self.embedding_backend = emb
        self.rerank_backend = rr
        if emb == "api" and not self.effective_embedding_api_key():
            raise ValueError(
                "EMBEDDING_BACKEND='api' 缺少有效 API Key（请配置 EMBEDDING_API_KEY、"
                "OPENAI_API_KEY 或 DASHSCOPE_API_KEY），禁止静默回退到 local。"
            )
        if rr == "api" and not self.effective_rerank_api_key():
            raise ValueError(
                "RERANK_BACKEND='api' 缺少有效 API Key（请配置 RERANK_API_KEY、"
                "OPENAI_API_KEY 或 DASHSCOPE_API_KEY），禁止静默回退到 local。"
            )
        return self

    def cors_origins_list(self) -> list[str]:
        """解析逗号分隔的 CORS 白名单源列表。"""
        origins = [o.strip() for o in (self.cors_allow_origins or "").split(",") if o.strip()]
        return origins or [o.strip() for o in DEFAULT_CORS_ALLOW_ORIGINS.split(",")]

    @computed_field
    @property
    def project_root(self) -> Path:
        return resolve_project_root(self.project_root_override or None)

    @computed_field
    @property
    def data_dir(self) -> Path:
        return self.project_root / self.data_rel_dir

    @computed_field
    @property
    def sandbox_dir(self) -> Path:
        return self.data_dir / "sandbox"

    @computed_field
    @property
    def runbooks_pdf_dir(self) -> Path:
        return self.sandbox_dir / "runbooks_pdf"

    @computed_field
    @property
    def runbooks_md_dir(self) -> Path:
        return self.sandbox_dir / "runbooks_md"

    @computed_field
    @property
    def logs_dir(self) -> Path:
        return self.sandbox_dir / "logs"

    @computed_field
    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @computed_field
    @property
    def traces_dir(self) -> Path:
        return self.data_dir / "traces"

    @computed_field
    @property
    def datasets_dir(self) -> Path:
        return self.data_dir / "datasets"

    @computed_field
    @property
    def metrics_db_path(self) -> Path:
        return self.runtime_dir / "ops_metrics.db"

    @computed_field
    @property
    def rag_cache_path(self) -> Path:
        return self.runtime_dir / "rag_index_cache.json"

    @computed_field
    @property
    def reports_dir(self) -> Path:
        return self.project_root / self.reports_rel_dir

    @computed_field
    @property
    def docs_dir(self) -> Path:
        return self.project_root / self.docs_rel_dir

    def effective_api_key(self) -> str:
        """返回生效的 API Key：优先 OPENAI_API_KEY，缺省时兼容 DASHSCOPE_API_KEY。"""
        if self.openai_api_key.strip():
            return self.openai_api_key.strip()
        if self.dashscope_api_key.strip():
            return self.dashscope_api_key.strip()
        return ""

    def effective_base_url(self) -> str:
        """当使用 DASHSCOPE_API_KEY 且未自定义 OPENAI_BASE_URL 时，自动指向百炼兼容地址。"""
        if self.openai_base_url.strip():
            return self.openai_base_url.strip()
        if self.dashscope_api_key.strip() and not self.openai_api_key.strip():
            return DASHSCOPE_COMPAT_BASE_URL
        return DASHSCOPE_COMPAT_BASE_URL

    def effective_embedding_api_key(self) -> str:
        """返回 Embedding API 生效密钥：优先 EMBEDDING_API_KEY，其次复用全局 LLM Key。"""
        if self.embedding_api_key.strip():
            return self.embedding_api_key.strip()
        return self.effective_api_key()

    def effective_embedding_base_url(self) -> str:
        """返回 Embedding API 基地址：优先 EMBEDDING_BASE_URL，否则复用 OpenAI 兼容基地址。"""
        if self.embedding_base_url.strip():
            return self.embedding_base_url.strip()
        return self.effective_base_url()

    def effective_rerank_api_key(self) -> str:
        """返回 Rerank API 生效密钥：优先 RERANK_API_KEY，其次复用全局 LLM Key。"""
        if self.rerank_api_key.strip():
            return self.rerank_api_key.strip()
        return self.effective_api_key()

    def effective_rerank_base_url(self) -> str:
        """返回 Rerank API 地址：优先 RERANK_BASE_URL；百炼环境下默认指向 DashScope Text Rerank 端点。"""
        if self.rerank_base_url.strip():
            return self.rerank_base_url.strip()
        base = self.effective_base_url().rstrip("/")
        if "dashscope.aliyuncs.com" in base.lower() or (
            self.dashscope_api_key.strip() and not self.openai_api_key.strip()
        ):
            return DASHSCOPE_RERANK_URL
        return f"{base}/rerank"

    def is_live_ready(self) -> bool:
        """检查是否满足真实大模型调用条件。"""
        return self.llm_mode == "live" and bool(self.effective_api_key())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取缓存的全局配置单例。"""
    return Settings()
