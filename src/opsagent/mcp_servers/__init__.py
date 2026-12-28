"""官方 MCP Python SDK 工具服务器包（ops-logs / ops-sql / ops-probe / ops-kb）与统一客户端管理器。"""

from __future__ import annotations

try:
    # mcp >= 2.0 官方 SDK 已将 FastMCP 更名为 MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # pragma: no cover - 兼容 mcp 1.x
    from mcp.server.fastmcp import FastMCP  # type: ignore[no-redef]

__all__ = ["FastMCP"]
