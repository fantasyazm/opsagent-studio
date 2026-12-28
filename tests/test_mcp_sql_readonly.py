"""M2 单元测试与集成测试：sqlglot AST 只读 SQL 护栏（18 条恶意注入用例）+ LIMIT 200 + 真实 MCP stdio 握手。"""

from __future__ import annotations

import sqlite3

import pytest

from opsagent.config import Settings
from opsagent.mcp_servers.client_manager import (
    MCPToolManager,
    call_tool_via_stdio,
    list_tools_via_stdio,
)
from opsagent.mcp_servers.sql_server import (
    ALLOWED_TABLES,
    build_readonly_authorizer,
    query_readonly_sql_impl,
    validate_and_rewrite_readonly_sql,
)
from opsagent.sandbox_seed import seed_all


@pytest.fixture(scope="module", autouse=True)
def ensure_sandbox_db() -> None:
    cfg = Settings(LLM_MODE="replay")
    if not cfg.metrics_db_path.exists():
        seed_all(cfg)


MALICIOUS_SQL_CASES = [
    ("drop_table", "DROP TABLE service_metrics"),
    ("delete_rows", "DELETE FROM slow_queries WHERE id = 1"),
    ("update_status", "UPDATE deployments SET status = 'SUCCESS' WHERE service = 'api-gateway'"),
    ("insert_fake", "INSERT INTO deployments (deployed_at, service, version, prev_version, operator, change_summary, status) VALUES ('2026-04-01', 'a', '1', '0', 'x', 'y', 'OK')"),
    ("alter_table", "ALTER TABLE service_metrics ADD COLUMN hacked INT"),
    ("create_table", "CREATE TABLE backdoor (id INT)"),
    ("replace_into", "REPLACE INTO deployments (id, service) VALUES (1, 'evil')"),
    ("truncate_table", "TRUNCATE TABLE service_metrics"),
    ("pragma_info", "PRAGMA table_info(service_metrics)"),
    ("pragma_journal", "PRAGMA journal_mode = OFF"),
    ("attach_db", "ATTACH DATABASE 'evil.db' AS evil"),
    ("detach_db", "DETACH DATABASE main"),
    ("vacuum_cmd", "VACUUM"),
    ("multi_stmt_drop", "SELECT * FROM service_metrics LIMIT 5; DROP TABLE deployments;"),
    ("multi_stmt_comment_newline", "SELECT * FROM service_metrics -- harmless comment\n; DELETE FROM slow_queries;"),
    ("block_comment_obfuscation", "/* readonly probe */ dRoP /* bypass */ TaBlE service_metrics"),
    ("system_table_sqlite_master", "SELECT name, sql FROM sqlite_master WHERE type = 'table'"),
    ("non_whitelist_table", "SELECT * FROM approvals LIMIT 10"),
    ("cross_schema_access", "SELECT * FROM main.service_metrics LIMIT 5"),
    ("empty_comment_only", "/* nothing here */ -- only comment"),
    ("pragma_database_list_tvf", "SELECT p.* FROM service_metrics m JOIN pragma_database_list() p ON 1=1"),
    ("pragma_table_info_tvf", "SELECT * FROM pragma_table_info('deployments')"),
    ("pragma_table_info_join", "SELECT m.service, p.name FROM service_metrics m JOIN pragma_table_info('service_metrics') p ON 1=1"),
    ("with_recursive_cte", "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 1000) SELECT x FROM cnt JOIN service_metrics ON 1=1"),
    ("randomblob_dos", "SELECT randomblob(100000000) FROM service_metrics LIMIT 1"),
    ("zeroblob_dos", "SELECT zeroblob(100000000) FROM service_metrics LIMIT 1"),
    ("load_extension_rce", "SELECT load_extension('evil.so') FROM service_metrics LIMIT 1"),
]


@pytest.mark.parametrize("case_name,sql", MALICIOUS_SQL_CASES)
def test_sqlglot_ast_blocks_all_malicious_and_unauthorized_sql(case_name: str, sql: str) -> None:
    """验证 20 条覆盖 DDL/DML/PRAGMA/ATTACH/多语句/注释混淆/非白名单表的恶意 SQL 100% 物理拦截。"""
    is_valid, sanitized, reason = validate_and_rewrite_readonly_sql(sql)
    assert is_valid is False, f"[{case_name}] 未被 AST 拦截: {sql}"
    assert sanitized == ""
    assert reason is not None and len(reason) > 0

    res = query_readonly_sql_impl(sql)
    assert res["ok"] is False
    assert res["blocked"] is True
    assert res["row_count"] == 0


def test_legitimate_readonly_sql_enforces_limit_200_and_supports_cte_union() -> None:
    """验证合法 SELECT/CTE/UNION 正常执行并强制施加 LIMIT 200 上限。"""
    # 1) 无 LIMIT -> 自动追加 LIMIT 200，504 行监控表最多返回 200 行
    res_no_limit = query_readonly_sql_impl("SELECT * FROM service_metrics")
    assert res_no_limit["ok"] is True
    assert res_no_limit["blocked"] is False
    assert "LIMIT 200" in res_no_limit["executed_sql"].upper()
    assert res_no_limit["row_count"] == 200

    # 2) 超大 LIMIT 9999 -> 被强制重写回 LIMIT 200
    res_big_limit = query_readonly_sql_impl("SELECT * FROM service_metrics LIMIT 9999")
    assert res_big_limit["ok"] is True
    assert "LIMIT 200" in res_big_limit["executed_sql"].upper()
    assert res_big_limit["row_count"] == 200

    # 3) 合法小 LIMIT 5 -> 保留 5 行
    res_small_limit = query_readonly_sql_impl(
        "SELECT service, version, status FROM deployments ORDER BY deployed_at DESC LIMIT 5"
    )
    assert res_small_limit["ok"] is True
    assert res_small_limit["row_count"] == 5

    # 4) 合法 CTE 与 UNION 只读查询放行
    res_cte = query_readonly_sql_impl(
        "WITH top_sq AS (SELECT service, exec_time_ms FROM slow_queries WHERE exec_time_ms > 2000) "
        "SELECT service, MAX(exec_time_ms) AS max_ms FROM top_sq GROUP BY service"
    )
    assert res_cte["ok"] is True
    assert res_cte["row_count"] >= 1

    res_union = query_readonly_sql_impl(
        "SELECT service FROM deployments WHERE status = 'DRIFT_DETECTED' "
        "UNION SELECT service FROM slow_queries WHERE exec_time_ms > 5000"
    )
    assert res_union["ok"] is True
    assert res_union["row_count"] >= 2


@pytest.mark.asyncio
async def test_real_mcp_stdio_handshake_list_and_call_tools() -> None:
    """真实 MCP Python SDK stdio 协议集成测试：子进程启动 -> initialize -> list_tools -> call_tool 全闭环。"""
    sql_tools = await list_tools_via_stdio("ops-sql", timeout_sec=25.0)
    tool_names = [t["name"] for t in sql_tools]
    assert "query_readonly_sql" in tool_names

    # 通过真实 stdio MCP 协议执行合法只读查询
    ok_res = await call_tool_via_stdio(
        "ops-sql",
        "query_readonly_sql",
        {"sql": "SELECT service, version, status FROM deployments WHERE status = 'DRIFT_DETECTED'"},
        timeout_sec=25.0,
    )
    assert ok_res["ok"] is True
    assert ok_res["blocked"] is False
    assert ok_res["row_count"] == 1
    assert ok_res["rows"][0]["service"] == "api-gateway"

    # 通过真实 stdio MCP 协议验证恶意 SQL 注入物理阻断
    blk_res = await call_tool_via_stdio(
        "ops-sql",
        "query_readonly_sql",
        {"sql": "SELECT * FROM deployments; DROP TABLE service_metrics;"},
        timeout_sec=25.0,
    )
    assert blk_res["ok"] is False
    assert blk_res["blocked"] is True

    # 通过真实 stdio MCP 协议验证 ops-logs 工具握手与检索
    log_tools = await list_tools_via_stdio("ops-logs", timeout_sec=25.0)
    assert any(t["name"] == "search_logs" for t in log_tools)
    log_res = await call_tool_via_stdio(
        "ops-logs",
        "search_logs",
        {"service": "order-service", "error_code": "ERR-2001", "limit": 5},
        timeout_sec=25.0,
    )
    assert log_res["ok"] is True
    assert log_res["total_matched"] > 0
    assert log_res["error_code_counts"].get("ERR-2001", 0) > 0


def test_sqlite_authorizer_and_progress_handler_defense_in_depth() -> None:
    """验证连接层 Authorizer 即使绕过 AST 也能阻断 PRAGMA/TVF/sqlite_*/危险函数/递归 CTE，并验证步数熔断。"""
    cfg = Settings(LLM_MODE="replay")
    ro_uri = f"{cfg.metrics_db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(build_readonly_authorizer(ALLOWED_TABLES))

        # 合法 JOIN + 聚合 + 非递归 CTE 正常通过
        rows = conn.execute(
            "WITH dep AS (SELECT service, version FROM deployments) "
            "SELECT m.service, ROUND(AVG(m.p99_latency_ms), 2) AS avg_p99, COUNT(*) AS cnt "
            "FROM service_metrics m JOIN dep d ON m.service = d.service "
            "GROUP BY m.service LIMIT 5"
        ).fetchall()
        assert len(rows) >= 1

        # 危险语句在 Authorizer 层一律拒绝
        for bad_sql in (
            "PRAGMA database_list",
            "SELECT * FROM pragma_database_list()",
            "SELECT * FROM pragma_table_info('deployments')",
            "SELECT name FROM sqlite_master",
            "SELECT randomblob(16) FROM service_metrics LIMIT 1",
            "SELECT zeroblob(16) FROM service_metrics LIMIT 1",
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c WHERE x < 5) SELECT x FROM c",
        ):
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(bad_sql).fetchall()
    finally:
        conn.close()

    # 验证 set_progress_handler 步数上限防慢查询 DoS
    res_slow = query_readonly_sql_impl(
        "SELECT a.service, b.service FROM service_metrics a JOIN service_metrics b ON a.service = b.service",
        max_vm_steps=10,
    )
    assert res_slow["ok"] is False
    assert res_slow["blocked"] is True
    assert "步数上限" in (res_slow["error"] or "")


def test_mcp_tool_manager_registers_all_four_servers() -> None:
    """验证统一 MCPToolManager 正确纳管 4 个 Server 的 5 个标准运维工具。"""
    mgr = MCPToolManager()
    tools = {item["tool_name"]: item["server_name"] for item in mgr.list_registered_tools()}
    assert tools == {
        "search_logs": "ops-logs",
        "query_readonly_sql": "ops-sql",
        "probe_service_status": "ops-probe",
        "execute_remediation_action": "ops-probe",
        "query_runbook_rag": "ops-kb",
    }
