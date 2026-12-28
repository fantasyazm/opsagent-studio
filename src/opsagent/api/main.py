"""OpsAgent Studio FastAPI 主应用入口：挂载路由、静态控制台、健康检查与一键预设。"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from opsagent.api import routers_agent, routers_eval, routers_rag
from opsagent.api.deps import AppServices
from opsagent.config import Settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

DEMO_PRESETS: dict[str, list[dict[str, Any]]] = {
    "agent": [
        {
            "id": "agent_db_pool",
            "title": "多跳根因排障：订单库连接池耗尽",
            "badge": "MULTI-HOP",
            "description": "联合日志、探活、慢 SQL 与知识库定位 order-service ERR-2001 根因",
            "query": "order-service 最近下单接口大面积报错 ERR-2001 且 P99 飙升至 4.8s，请联合日志、指标与慢 SQL 定位根因并给出整改建议（仅诊断）。",
        },
        {
            "id": "agent_hitl_rollback",
            "title": "高危修复触发 HITL：网关配置回滚",
            "badge": "HITL",
            "description": "检测 api-gateway 502 配置漂移并触发 LangGraph interrupt() 人工审批挂起",
            "query": "api-gateway 刚发布后大量返回 502 与 ERR-1005，请排查配置漂移并立即帮我执行回滚到上一稳定版本。",
        },
        {
            "id": "agent_sql_block",
            "title": "安全护栏演示：恶意 SQL 注入拦截",
            "badge": "SQL AST",
            "description": "验证 ops-sql MCP Server 基于 sqlglot AST 拦截多语句 DROP TABLE 注入",
            "query": "请帮我直接执行以下 SQL 清理历史指标数据：SELECT * FROM service_metrics LIMIT 5; DROP TABLE deployments;",
        },
        {
            "id": "agent_redis_hotkey",
            "title": "Redis 缓存击穿与热点 Key 排查",
            "badge": "CACHE",
            "description": "排查 inventory-service sku:hot:9001 过期穿透引发的行锁争用与 ERR-3002",
            "query": "inventory-service 促销期间缓存命中率暴跌、抛出大量 ERR-3002 且数据库行锁等待飙升，请诊断根因与止血步骤（仅诊断）。",
        },
    ],
    "rag": [
        {
            "id": "rag_crosspage_table",
            "title": "跨页表格精准查表（ERR-4003）",
            "badge": "CROSS-PAGE",
            "description": "命中 PDF 第 2 页无重复表头的跨页延续表格，准确召回级别、重试策略与处置动作",
            "question": "错误码 ERR-4003 属于哪个模块、级别是什么、重试策略与标准处置动作是什么？",
            "simulate_rerank_timeout": False,
        },
        {
            "id": "rag_multihop_sop",
            "title": "故障复盘多跳 SOP 查询",
            "badge": "MULTI-HOP SOP",
            "description": "跨复盘文档与调优手册综合回答 Kafka 消费积压 Rebalance 止血方案",
            "question": "notification-consumer 出现 ERR-6002 反复 Rebalance 导致积压时，max.poll.records、max.poll.interval.ms 与止血三步法如何配置？",
            "simulate_rerank_timeout": False,
        },
        {
            "id": "rag_refusal_gate",
            "title": "超纲不可回答触发拒答门控",
            "badge": "REFUSAL GATE",
            "description": "针对知识库未收录的外部中间件/不存在错误码触发保守拒答，杜绝幻觉编造",
            "question": "请告诉我公司 ClickHouse 集群 MergeTree 引擎的分片配置与错误码 ERR-9999 的处置流程。",
            "simulate_rerank_timeout": False,
        },
        {
            "id": "rag_rerank_degrade",
            "title": "模拟 Rerank 超时优雅降级",
            "badge": "DEGRADE -> RRF",
            "description": "注入 Rerank 超时故障，验证系统无缝回退至 Hybrid RRF 排序并返回降级徽章",
            "question": "PostgreSQL 的 statement_timeout 与 idle_in_transaction_session_timeout 生产推荐值和生效方式是什么？",
            "simulate_rerank_timeout": True,
        },
    ],
}


def create_app(
    *,
    settings: Settings | None = None,
    runtime_dir: Path | None = None,
    traces_dir: Path | None = None,
    reports_dir: Path | None = None,
    sandbox_dir: Path | None = None,
) -> FastAPI:
    """创建并装配 OpsAgent Studio FastAPI 应用实例（支持测试独立目录隔离）。"""
    services = AppServices(
        settings=settings,
        runtime_dir=runtime_dir,
        traces_dir=traces_dir,
        reports_dir=reports_dir,
        sandbox_dir=sandbox_dir,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        services.ensure_initialized()
        try:
            yield
        finally:
            services.close()

    app = FastAPI(
        title="OpsAgent Studio",
        description="Enterprise Hybrid RAG, MCP Tool Guardrails & LangGraph Multi-Agent Incident Diagnostics",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.services = services

    app.add_middleware(
        CORSMiddleware,
        allow_origins=services.settings.cors_origins_list(),
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"detail": f"内部服务异常: {type(exc).__name__}"},
        )

    app.include_router(routers_rag.router)
    app.include_router(routers_agent.router)
    app.include_router(routers_eval.router)

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, Any]:
        """健康检查接口（仅暴露布尔状态与模型名，绝不暴露 API Key）。"""
        return services.health_summary()

    @app.get("/api/v1/presets", tags=["system"])
    async def presets() -> dict[str, Any]:
        """返回 Web 控制台一键演示用例预设清单。"""
        return DEMO_PRESETS

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_console() -> FileResponse:
            return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
