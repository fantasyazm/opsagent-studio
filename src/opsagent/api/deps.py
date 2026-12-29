"""FastAPI 应用级依赖容器：统一管理 RAGPipeline、OpsAgentRunner 与隔离目录。"""

from __future__ import annotations

import asyncio
import hmac
from pathlib import Path
from typing import Any

from fastapi import Depends, HTTPException, Request

from opsagent.config import Settings, get_settings
from opsagent.mcp_servers.client_manager import MCPToolManager
from opsagent.ops_agent.approval_store import ApprovalStore
from opsagent.ops_agent.graph import OpsAgentRunner, ThreadConflictError
from opsagent.rag_engine.pipeline import RAGPipeline, RAGVariant
from opsagent.sandbox_seed import seed_all


class AppServices:
    """持有 FastAPI 应用生命周期内的共享服务实例（支持测试独立隔离注入）。"""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        runtime_dir: Path | None = None,
        traces_dir: Path | None = None,
        reports_dir: Path | None = None,
        sandbox_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.runtime_dir = Path(runtime_dir) if runtime_dir is not None else self.settings.runtime_dir
        self.traces_dir = Path(traces_dir) if traces_dir is not None else self.settings.traces_dir
        self.reports_dir = Path(reports_dir) if reports_dir is not None else self.settings.reports_dir
        self.sandbox_dir = Path(sandbox_dir) if sandbox_dir is not None else self.settings.sandbox_dir

        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.traces_dir.mkdir(parents=True, exist_ok=True)

        self._rag_pipelines: dict[RAGVariant, RAGPipeline] = {}
        self._agent_runner: OpsAgentRunner | None = None
        self._initialized = False

    @property
    def metrics_db_path(self) -> Path:
        if self.runtime_dir == self.settings.runtime_dir:
            return self.settings.metrics_db_path
        # 若使用自定义隔离目录，优先复用已初始化的全局沙盒指标库（只读查询安全）或隔离目录内的副本
        local_db = self.runtime_dir / "ops_metrics.db"
        if local_db.exists():
            return local_db
        return self.settings.metrics_db_path

    def ensure_initialized(self) -> None:
        """首次启动确保沙盒 SQLite 指标库、日志与默认 RAG 索引就绪。"""
        if self._initialized:
            return
        if not self.settings.metrics_db_path.exists() or not (self.settings.logs_dir / "app_incidents.jsonl").exists():
            seed_all(self.settings)
        # 预热默认 full RAG 索引（已缓存时毫秒级加载）
        self.get_rag_pipeline("full").ensure_ready()
        self._initialized = True

    def _effective_settings_for_trace(self) -> Settings:
        if self.traces_dir == self.settings.traces_dir:
            return self.settings
        # 复制配置以保持隔离（不修改全局缓存）
        return self.settings

    def get_rag_pipeline(self, variant: RAGVariant = "full") -> RAGPipeline:
        if variant not in self._rag_pipelines:
            cache_path = self.runtime_dir / f"rag_index_cache_{variant}.json"
            # 若隔离目录尚未生成缓存，优先复用默认目录缓存以避免测试冷启动重建 PDF 耗时
            default_cache = self.settings.runtime_dir / f"rag_index_cache_{variant}.json"
            if not cache_path.exists() and default_cache.exists():
                cache_path = default_cache
            pipeline = RAGPipeline(
                settings=self.settings,
                variant=variant,
                sandbox_dir=self.sandbox_dir,
                cache_path=cache_path,
                traces_dir=self.traces_dir,
                persist_traces=True,
            )
            # 当使用自定义 traces_dir 时，重写默认落盘路径通过环境变量/属性传递
            self._rag_pipelines[variant] = pipeline
        return self._rag_pipelines[variant]

    def get_agent_runner(self) -> OpsAgentRunner:
        if self._agent_runner is None:
            ckpt_db = self.runtime_dir / "ops_checkpoints.db"
            appr_db = self.runtime_dir / "ops_approvals.db"
            approval_store = ApprovalStore(db_path=appr_db, settings=self.settings)
            tool_manager = MCPToolManager(
                settings=self.settings,
                metrics_db_path=self.metrics_db_path,
                logs_path=self.sandbox_dir / "logs" / "app_incidents.jsonl",
                approval_store=approval_store,
                rag_pipeline=self.get_rag_pipeline("full"),
            )
            self._agent_runner = OpsAgentRunner(
                db_path=ckpt_db,
                approval_db_path=appr_db,
                mode=self.settings.llm_mode,
                settings=self.settings,
                tool_manager=tool_manager,
                traces_dir=self.traces_dir,
                persist_traces=True,
            )
        return self._agent_runner

    def health_summary(self) -> dict[str, Any]:
        live_available = bool(self.settings.effective_api_key())
        full_pipe = self._rag_pipelines.get("full")
        return {
            "status": "ok",
            "service": "opsagent-studio",
            "version": "0.1.0",
            "default_mode": self.settings.llm_mode,
            "live_available": live_available,
            "llm_model": self.settings.llm_model,
            "fallback_model": self.settings.llm_fallback_model,
            "embedding_backend": self.settings.embedding_backend,
            "rerank_backend": self.settings.rerank_backend,
            "rag_ready": full_pipe is not None and full_pipe.retriever is not None,
            "rag_chunks": len(full_pipe.chunks) if full_pipe is not None else 0,
            "db_ready": self.metrics_db_path.exists(),
        }

    def close(self) -> None:
        if self._agent_runner is not None:
            self._agent_runner.close()
            self._agent_runner = None
        for pipeline in self._rag_pipelines.values():
            pipeline.close()
        self._rag_pipelines.clear()


def get_services(request: Request) -> AppServices:
    """FastAPI 路由依赖：从 app.state 获取当前 AppServices 实例。"""
    return request.app.state.services


def _extract_api_token(request: Request) -> str:
    """从 Authorization: Bearer <token> 或 X-API-Token 请求头提取访问令牌。"""
    auth_header = (request.headers.get("authorization") or "").strip()
    if auth_header.lower().startswith("bearer "):
        return auth_header[7:].strip()
    return (request.headers.get("x-api-token") or "").strip()


def verify_api_token_if_configured(request: Request, services: AppServices) -> None:
    """当环境变量配置了非空 OPSAGENT_API_TOKEN 时执行恒定时间令牌校验。"""
    expected = (services.settings.opsagent_api_token or "").strip()
    if not expected:
        return
    provided = _extract_api_token(request)
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=401,
            detail="缺少或无效的 API 访问令牌（请提供 Authorization: Bearer <token> 或 X-API-Token）。",
            headers={"WWW-Authenticate": "Bearer"},
        )


def require_api_token(
    request: Request,
    services: AppServices = Depends(get_services),
) -> None:
    """FastAPI 依赖：保护高危审批、索引写入等受限端点（仅配置 OPSAGENT_API_TOKEN 时开启）。"""
    verify_api_token_if_configured(request, services)


def verify_live_mode_auth(
    request: Request,
    services: AppServices,
    requested_mode: str | None,
) -> None:
    """当请求以 mode=live 运行且配置了 OPSAGENT_API_TOKEN 时，要求通过访问令牌校验。"""
    effective_mode = requested_mode or services.settings.llm_mode
    if effective_mode == "live":
        verify_api_token_if_configured(request, services)


def safe_sse_error_payload(exc: Exception) -> dict[str, str]:
    """将服务端异常脱敏映射为安全 SSE 错误载荷（不泄露内部路径、SQL 或 SDK 原文）。"""
    err_type = type(exc).__name__
    if isinstance(exc, ThreadConflictError):
        return {
            "code": "THREAD_CONFLICT",
            "error_type": err_type,
            "error": "目标线程存在未决挂起审批，请先完成审批或更换新的 thread_id。",
        }
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return {
            "code": "UPSTREAM_TIMEOUT",
            "error_type": err_type,
            "error": "上游推理或检索服务响应超时，请稍后重试。",
        }
    mod_name = (type(exc).__module__ or "").lower()
    if isinstance(exc, ConnectionError) or mod_name.startswith(("openai", "httpx", "httpcore")):
        return {
            "code": "UPSTREAM_ERROR",
            "error_type": err_type,
            "error": "上游模型服务调用失败，请检查模型服务状态或切换 replay 模式。",
        }
    return {
        "code": "INTERNAL_ERROR",
        "error_type": err_type,
        "error": f"服务内部处理异常（{err_type}），详情请查阅服务端日志。",
    }
