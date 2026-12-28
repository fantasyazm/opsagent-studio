"""官方 MCP Server (`ops-kb`)：桥接 M1 混合检索 RAGPipeline，提供运维手册与复盘 SOP 检索。

独立运行方式：
    python -X utf8 -m opsagent.mcp_servers.kb_server
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from opsagent.config import Settings, get_settings
from opsagent.mcp_servers import FastMCP
from opsagent.rag_engine.pipeline import RAGPipeline

mcp = FastMCP("ops-kb")


@lru_cache(maxsize=1)
def _get_rag_pipeline() -> RAGPipeline:
    settings = get_settings()
    pipe = RAGPipeline(settings=settings, variant="full", persist_traces=False)
    pipe.build_index(force=False)
    return pipe


def query_runbook_rag_impl(
    query: str,
    *,
    top_k: int = 5,
    pipeline: RAGPipeline | None = None,
) -> dict[str, Any]:
    """检索运维手册、跨页参数表与故障复盘 SOP，返回带 Citation 溯源的结构化证据。"""
    if not query or not query.strip():
        return {
            "ok": False,
            "error": "query 参数不能为空。",
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "refused": True,
            "evidence": [],
        }

    pipe = pipeline or _get_rag_pipeline()
    ans = pipe.query(query, top_k=top_k)
    return {
        "ok": True,
        "answer": ans.answer,
        "citations": ans.citations,
        "confidence": ans.confidence,
        "refused": ans.refused,
        "refusal_reason": ans.refusal_reason,
        "degraded": ans.degraded,
        "evidence": ans.evidence[:3],
    }


@mcp.tool()
def query_runbook_rag(query: str, top_k: int = 5) -> dict[str, Any]:
    """查询企业级运维知识库 RAG 引擎，返回带 Citation 的故障 SOP 与参数规范。"""
    return query_runbook_rag_impl(query, top_k=top_k)


if __name__ == "__main__":
    mcp.run(transport="stdio")
