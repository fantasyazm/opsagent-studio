"""全局配置管理（Pydantic Settings v2，全相对路径，零硬编码密钥）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHSCOPE_COMPAT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"


class Settings(BaseSettings):
    """OpsAgent Studio 统一配置。"""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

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

    # 向量与重排配置
    embedding_backend: Literal["local", "api"] = Field(default="local", alias="EMBEDDING_BACKEND")
    embedding_model: str = Field(default="text-embedding-v3", alias="EMBEDDING_MODEL")
    rerank_backend: Literal["local", "api"] = Field(default="local", alias="RERANK_BACKEND")
    rerank_timeout_sec: float = Field(default=1.5, alias="RERANK_TIMEOUT_SEC")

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

    @computed_field
    @property
    def project_root(self) -> Path:
        return PROJECT_ROOT

    @computed_field
    @property
    def data_dir(self) -> Path:
        return PROJECT_ROOT / self.data_rel_dir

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
        return PROJECT_ROOT / self.reports_rel_dir

    @computed_field
    @property
    def docs_dir(self) -> Path:
        return PROJECT_ROOT / self.docs_rel_dir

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

    def is_live_ready(self) -> bool:
        """检查是否满足真实大模型调用条件。"""
        return self.llm_mode == "live" and bool(self.effective_api_key())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取缓存的全局配置单例。"""
    return Settings()
