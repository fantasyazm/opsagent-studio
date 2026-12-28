"""官方 MCP Server (`ops-sql`)：带 sqlglot AST 强校验与 SQLite 只读 URI 纵深防御的监控查询服务。

独立运行方式：
    python -X utf8 -m opsagent.mcp_servers.sql_server
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

from opsagent.config import get_settings
from opsagent.mcp_servers import FastMCP

mcp = FastMCP("ops-sql")

ALLOWED_TABLES: frozenset[str] = frozenset(
    {
        "service_metrics",
        "slow_queries",
        "service_topology",
        "deployments",
    }
)

MAX_ROW_LIMIT = 200
MAX_SQLITE_PROGRESS_STEPS = 200_000
PROGRESS_HANDLER_INTERVAL = 1_000

# 禁止出现的系统/危险函数名与前缀（不区分大小写）
FORBIDDEN_IDENT_PREFIXES: tuple[str, ...] = (
    "pragma_",
    "sqlite_",
)
FORBIDDEN_FUNCTIONS: frozenset[str] = frozenset(
    {
        "load_extension",
        "randomblob",
        "zeroblob",
        "fts3_tokenizer",
        "edit",
        "readfile",
        "writefile",
    }
)

# SQLite Authorizer 放行的安全只读标量/聚合函数白名单
ALLOWED_SQLITE_FUNCTIONS: frozenset[str] = frozenset(
    {
        "abs",
        "avg",
        "char",
        "coalesce",
        "count",
        "date",
        "datetime",
        "format",
        "glob",
        "group_concat",
        "hex",
        "ifnull",
        "iif",
        "instr",
        "json",
        "json_array_length",
        "json_extract",
        "json_type",
        "json_valid",
        "julianday",
        "length",
        "like",
        "lower",
        "ltrim",
        "max",
        "min",
        "nullif",
        "octet_length",
        "printf",
        "quote",
        "replace",
        "round",
        "rtrim",
        "sign",
        "strftime",
        "string_agg",
        "substr",
        "substring",
        "sum",
        "time",
        "total",
        "trim",
        "typeof",
        "unicode",
        "unixepoch",
        "upper",
    }
)


def _is_forbidden_name(name: str | None) -> bool:
    """检查表名、函数名或标识符是否命中危险前缀或禁止函数集合。"""
    low = (name or "").strip().lower()
    if not low:
        return False
    if any(low.startswith(prefix) for prefix in FORBIDDEN_IDENT_PREFIXES):
        return True
    return low in FORBIDDEN_FUNCTIONS


def build_readonly_authorizer(
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
):
    """构造 SQLite 连接层严格白名单 Authorizer（仅放行只读 SELECT/白名单表/安全只读函数）。"""
    normalized_tables = frozenset(t.strip().lower() for t in allowed_tables)

    def _authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        _db_name: str | None,
        _trigger_name: str | None,
    ) -> int:
        if action == sqlite3.SQLITE_SELECT:
            return sqlite3.SQLITE_OK
        if action == sqlite3.SQLITE_READ:
            tbl = (arg1 or "").strip().lower()
            col = (arg2 or "").strip().lower()
            if not tbl:
                # CTE / 子查询派生结果列（非底层物理表），检查列名无危险前缀后放行
                if _is_forbidden_name(col):
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            if _is_forbidden_name(tbl) or _is_forbidden_name(col):
                return sqlite3.SQLITE_DENY
            if tbl in normalized_tables:
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        if action == sqlite3.SQLITE_FUNCTION:
            fn = (arg2 or "").strip().lower()
            if fn in ALLOWED_SQLITE_FUNCTIONS and not _is_forbidden_name(fn):
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY
        # 显式拒绝 SQLITE_PRAGMA / SQLITE_RECURSIVE 及一切写/DDL/系统指令
        return sqlite3.SQLITE_DENY

    return _authorizer

# 动态收集 sqlglot 中所有写操作、DDL、系统指令与事务控制节点类型
_FORBIDDEN_EXPR_NAMES = (
    "Insert",
    "Update",
    "Delete",
    "Drop",
    "Alter",
    "Create",
    "Command",
    "Pragma",
    "Attach",
    "Detach",
    "Merge",
    "TruncateTable",
    "Transaction",
    "Commit",
    "Rollback",
    "Set",
    "Grant",
    "Revoke",
    "Copy",
    "LoadData",
    "Into",
    "Cache",
    "Refresh",
    "Use",
)
FORBIDDEN_EXPRESSIONS: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, name)
    for name in _FORBIDDEN_EXPR_NAMES
    if hasattr(exp, name) and isinstance(getattr(exp, name), type)
)


def _enforce_limit_on_ast(stmt: exp.Expression, max_limit: int = MAX_ROW_LIMIT) -> exp.Expression:
    """检查并强制在顶层 SELECT/UNION 上施加 LIMIT <= max_limit 约束。"""
    limit_node = stmt.args.get("limit")
    if limit_node is None:
        return stmt.limit(max_limit)

    expr = limit_node.expression
    if isinstance(expr, exp.Literal) and expr.is_int:
        try:
            val = int(expr.this)
            if 1 <= val <= max_limit:
                return stmt
        except ValueError:
            pass
    # 超过上限、负数或非常量表达式统一重写为 max_limit
    return stmt.limit(max_limit)


def validate_and_rewrite_readonly_sql(
    sql: str,
    *,
    max_limit: int = MAX_ROW_LIMIT,
    allowed_tables: frozenset[str] = ALLOWED_TABLES,
) -> tuple[bool, str, str | None]:
    """使用 sqlglot AST 静态校验并改写只读 SQL。

    Returns:
        (is_valid, sanitized_sql_or_empty, error_reason_or_None)
    """
    if not isinstance(sql, str) or not sql.strip():
        return False, "", "SQL 语句为空。"

    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except ParseError as exc:
        return False, "", f"SQL 语法解析失败（已被安全护栏拦截）: {exc}"
    except Exception as exc:  # noqa: BLE001
        return False, "", f"SQL 解析异常（已被安全护栏拦截）: {exc}"

    statements = [st for st in parsed if st is not None]
    if len(statements) == 0:
        return False, "", "未检测到有效 SQL 语句（可能仅包含注释或空白）。"
    if len(statements) != 1:
        return False, "", f"禁止多语句/分号注入（检测到 {len(statements)} 条语句）。"

    stmt = statements[0]

    # 顶层仅允许 Select 或由纯 Select 组成的 Union
    if not isinstance(stmt, (exp.Select, exp.Union)):
        return (
            False,
            "",
            f"只读策略拦截：仅允许 SELECT 查询，禁止执行 {type(stmt).__name__} 语句。",
        )

    # 遍历整棵 AST，阻断任何嵌套写操作、DDL、PRAGMA、ATTACH、递归 CTE、危险函数与系统标识符
    for node in stmt.walk():
        if isinstance(node, FORBIDDEN_EXPRESSIONS):
            return (
                False,
                "",
                f"只读策略拦截：AST 检测到禁止的节点类型 {type(node).__name__}。",
            )
        if isinstance(node, exp.With) and bool(node.args.get("recursive")):
            return (
                False,
                "",
                "只读策略拦截：禁止使用递归 CTE（WITH RECURSIVE）。",
            )
        if isinstance(node, exp.Union):
            for branch in (node.this, node.expression):
                if not isinstance(branch, (exp.Select, exp.Union, exp.Subquery)):
                    return (
                        False,
                        "",
                        f"只读策略拦截：UNION 包含非法分支类型 {type(branch).__name__}。",
                    )
        if isinstance(node, exp.Anonymous):
            fn_name = (node.name or "").strip()
            if _is_forbidden_name(fn_name):
                return (
                    False,
                    "",
                    f"只读策略拦截：禁止调用危险或系统函数 `{fn_name}`。",
                )
        elif isinstance(node, exp.Func):
            sql_fn = ""
            try:
                sql_fn = node.sql_name() or ""
            except Exception:  # noqa: BLE001
                sql_fn = ""
            raw_fn = getattr(node, "name", "") or ""
            for candidate_fn in (sql_fn, raw_fn):
                if _is_forbidden_name(candidate_fn):
                    return (
                        False,
                        "",
                        f"只读策略拦截：禁止调用危险或系统函数 `{candidate_fn}`。",
                    )
        elif isinstance(node, exp.Identifier):
            ident_name = (node.name or "").strip()
            if _is_forbidden_name(ident_name):
                return (
                    False,
                    "",
                    f"只读策略拦截：禁止引用系统或危险标识符 `{ident_name}`。",
                )

    # 收集 CTE 局部别名，允许合法非递归 WITH 只读公用表表达式
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    # 白名单表校验：强制 exp.Table.this 为 Identifier 且表名非空，杜绝 PRAGMA TVF (exp.Anonymous) 绕过
    referenced_tables: list[str] = []
    for table in stmt.find_all(exp.Table):
        if table.catalog or table.db:
            return (
                False,
                "",
                f"只读策略拦截：禁止跨库或指定 Schema 访问（{table.sql(dialect='sqlite')}）。",
            )
        if not isinstance(table.this, exp.Identifier):
            return (
                False,
                "",
                f"表白名单拦截：禁止表值函数或非标准表引用（{table.sql(dialect='sqlite')}）。",
            )
        tname = (table.name or "").strip().lower()
        if not tname:
            return (
                False,
                "",
                f"表白名单拦截：检测到空表名引用（{table.sql(dialect='sqlite')}）。",
            )
        if _is_forbidden_name(tname):
            return (
                False,
                "",
                f"表白名单拦截：禁止访问系统或危险表 `{tname}`。",
            )
        if tname in cte_names:
            continue
        if tname not in allowed_tables:
            return (
                False,
                "",
                f"表白名单拦截：表 `{tname}` 不在允许查询列表 {sorted(allowed_tables)} 中。",
            )
        referenced_tables.append(tname)

    if not referenced_tables:
        return (
            False,
            "",
            f"只读策略拦截：查询必须显式访问白名单业务表 {sorted(allowed_tables)}。",
        )

    rewritten = _enforce_limit_on_ast(stmt, max_limit=max_limit)
    sanitized_sql = rewritten.sql(dialect="sqlite")
    return True, sanitized_sql, None


def query_readonly_sql_impl(
    sql: str,
    *,
    db_path: Path | None = None,
    max_limit: int = MAX_ROW_LIMIT,
    max_vm_steps: int = MAX_SQLITE_PROGRESS_STEPS,
) -> dict[str, Any]:
    """执行经过 sqlglot AST 强校验、SQLite Authorizer 白名单、步数上限与只读 URI 纵深防御的监控 SQL 查询。"""
    is_valid, sanitized_sql, reason = validate_and_rewrite_readonly_sql(sql, max_limit=max_limit)
    if not is_valid:
        return {
            "ok": False,
            "blocked": True,
            "error": reason or "SQL 未通过只读安全校验",
            "original_sql": sql,
            "executed_sql": None,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    settings = get_settings()
    target_db = db_path or settings.metrics_db_path
    if not target_db.exists():
        return {
            "ok": False,
            "blocked": False,
            "error": f"监控指标库不存在: {target_db.name}",
            "original_sql": sql,
            "executed_sql": sanitized_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }

    # 第二层纵深防御：SQLite 只读 URI + query_only + Authorizer 白名单 + VM 步数熔断
    ro_uri = f"{target_db.resolve().as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    step_state = {"steps": 0, "aborted": False}
    interval = max(1, min(PROGRESS_HANDLER_INTERVAL, max_vm_steps))

    def _progress_handler() -> int:
        step_state["steps"] += interval
        if step_state["steps"] > max_vm_steps:
            step_state["aborted"] = True
            return 1
        return 0

    try:
        conn = sqlite3.connect(ro_uri, uri=True, timeout=5.0)
        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(build_readonly_authorizer(ALLOWED_TABLES))
        conn.set_progress_handler(_progress_handler, interval)
        conn.row_factory = sqlite3.Row
        cur = conn.execute(sanitized_sql)
        fetched = cur.fetchmany(max_limit)
        columns = [desc[0] for desc in (cur.description or [])]
        rows = [dict(r) for r in fetched]
        return {
            "ok": True,
            "blocked": False,
            "error": None,
            "original_sql": sql,
            "executed_sql": sanitized_sql,
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "limit_enforced": max_limit,
        }
    except sqlite3.Error as exc:
        msg = str(exc)
        low_msg = msg.lower()
        is_security_block = (
            "not authorized" in low_msg
            or "authorizer" in low_msg
            or step_state["aborted"]
        )
        err_prefix = (
            "SQLite 查询超出安全步数上限（已中止）"
            if step_state["aborted"]
            else "SQLite 只读策略拦截"
            if is_security_block
            else "SQLite 只读执行失败"
        )
        return {
            "ok": False,
            "blocked": is_security_block,
            "error": f"{err_prefix}: {msg}",
            "original_sql": sql,
            "executed_sql": sanitized_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
        }
    finally:
        if conn is not None:
            conn.close()


@mcp.tool()
def query_readonly_sql(sql: str) -> dict[str, Any]:
    """只读查询监控指标数据库（强制 sqlglot AST 白名单校验、阻断一切写/DDL/注入语句并自动加 LIMIT 200）。"""
    return query_readonly_sql_impl(sql)


if __name__ == "__main__":
    mcp.run(transport="stdio")
