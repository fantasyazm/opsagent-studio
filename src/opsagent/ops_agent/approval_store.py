"""基于 SQLite 的幂等 HITL 审批存储与状态机。

状态机约束：
    PENDING -> APPROVED -> EXECUTED
    PENDING -> REJECTED

幂等键：
    approval_id = sha256(f"{thread_id}|{action}|{target_service}|{canonical_json(params)}")[:16]
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import Settings, get_settings


def canonical_json(data: dict[str, Any] | None) -> str:
    """生成稳定有序的紧凑 JSON 字符串用于幂等哈希计算。"""
    return json.dumps(data or {}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def compute_approval_id(
    thread_id: str,
    action: str,
    params: dict[str, Any] | None = None,
    *,
    target_service: str = "",
) -> str:
    """按 thread_id + 规范化 action + target_service + canonical_json(params) 生成 16 位确定性幂等 ID。"""
    norm_thread = thread_id.strip()
    norm_action = action.strip().lower()
    norm_service = target_service.strip().lower()
    raw = f"{norm_thread}|{norm_action}|{norm_service}|{canonical_json(params)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ApprovalStore:
    """SQLite 持久化审批状态机，保证高危修复动作严格审批与幂等防重。"""

    def __init__(
        self,
        db_path: Path | str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db_path = Path(db_path) if db_path is not None else (self.settings.runtime_dir / "ops_approvals.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_service TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    risk_level TEXT NOT NULL DEFAULT 'HIGH',
                    reason TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'PENDING',
                    operator TEXT,
                    comment TEXT,
                    execution_count INTEGER NOT NULL DEFAULT 0,
                    execution_result_json TEXT,
                    created_at TEXT NOT NULL,
                    decided_at TEXT,
                    executed_at TEXT
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_approvals_thread_id ON approvals(thread_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_approvals_status ON approvals(status)"
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        params = json.loads(row["params_json"]) if row["params_json"] else {}
        exec_res = json.loads(row["execution_result_json"]) if row["execution_result_json"] else None
        return {
            "approval_id": row["approval_id"],
            "thread_id": row["thread_id"],
            "action": row["action"],
            "target_service": row["target_service"],
            "service": row["target_service"],
            "params": params,
            "args": params,
            "risk_level": row["risk_level"],
            "reason": row["reason"],
            "status": row["status"],
            "operator": row["operator"],
            "comment": row["comment"],
            "execution_count": int(row["execution_count"]),
            "execution_result": exec_res,
            "created_at": row["created_at"],
            "decided_at": row["decided_at"],
            "executed_at": row["executed_at"],
        }

    def create_or_get_pending(
        self,
        *,
        thread_id: str,
        action: str,
        target_service: str,
        params: dict[str, Any] | None = None,
        reason: str = "",
        risk_level: str = "HIGH",
    ) -> dict[str, Any]:
        """创建审批单（若幂等键已存在则直接返回现有审批记录）。"""
        normalized_params = dict(params or {})
        approval_id = compute_approval_id(
            thread_id,
            action,
            normalized_params,
            target_service=target_service,
        )
        now = _utc_now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if existing is not None:
                conn.commit()
                return self._row_to_dict(existing)

            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, thread_id, action, target_service, params_json,
                    risk_level, reason, status, execution_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', 0, ?)
                """,
                (
                    approval_id,
                    thread_id,
                    action,
                    target_service,
                    canonical_json(normalized_params),
                    risk_level,
                    reason,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            conn.commit()
            assert row is not None
            return self._row_to_dict(row)

    def get(self, approval_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def get_by_thread(self, thread_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM approvals WHERE thread_id = ? ORDER BY created_at DESC",
                (thread_id,),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_pending_by_thread(self, thread_id: str) -> dict[str, Any] | None:
        """查询指定线程下是否存在未决 PENDING 审批单。"""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE thread_id = ? AND status = 'PENDING' ORDER BY created_at DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            return self._row_to_dict(row) if row is not None else None

    def list_all(self, *, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM approvals WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approvals ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def approve(
        self,
        approval_id: str,
        *,
        operator: str = "ops-admin",
        comment: str = "",
    ) -> dict[str, Any]:
        """审批通过：PENDING -> APPROVED；若已 EXECUTED 则原样返回并标记 idempotent_replay。"""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise KeyError(f"未找到审批单: {approval_id}")

            status = row["status"]
            if status == "REJECTED":
                conn.rollback()
                raise ValueError(f"审批单 {approval_id} 已被拒绝（REJECTED），不允许重新批准。")
            if status == "EXECUTED":
                conn.commit()
                rec = self._row_to_dict(row)
                rec["idempotent_replay"] = True
                return rec
            if status == "APPROVED":
                conn.commit()
                rec = self._row_to_dict(row)
                rec["idempotent_replay"] = False
                return rec

            now = _utc_now()
            cur = conn.execute(
                """
                UPDATE approvals
                SET status = 'APPROVED', operator = ?, comment = ?, decided_at = ?
                WHERE approval_id = ? AND status = 'PENDING'
                """,
                (operator, comment, now, approval_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise ValueError(f"审批单 {approval_id} 状态已变更，无法从 PENDING 流转至 APPROVED。")
            updated = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            conn.commit()
            assert updated is not None
            rec = self._row_to_dict(updated)
            rec["idempotent_replay"] = False
            return rec

    def reject(
        self,
        approval_id: str,
        *,
        operator: str = "ops-admin",
        comment: str = "",
    ) -> dict[str, Any]:
        """拒绝审批：严格仅允许 PENDING -> REJECTED；禁止将 APPROVED 或 EXECUTED 逆转为 REJECTED。"""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise KeyError(f"未找到审批单: {approval_id}")

            status = row["status"]
            if status == "REJECTED":
                conn.commit()
                rec = self._row_to_dict(row)
                rec["idempotent_replay"] = True
                return rec
            if status != "PENDING":
                conn.rollback()
                raise ValueError(
                    f"审批单 {approval_id} 当前状态为 {status}，仅 PENDING 状态允许拒绝（禁止逆转 {status} -> REJECTED）。"
                )

            now = _utc_now()
            cur = conn.execute(
                """
                UPDATE approvals
                SET status = 'REJECTED', operator = ?, comment = ?, decided_at = ?
                WHERE approval_id = ? AND status = 'PENDING'
                """,
                (operator, comment, now, approval_id),
            )
            if cur.rowcount != 1:
                conn.rollback()
                raise ValueError(f"审批单 {approval_id} 状态已变更，无法从 PENDING 流转至 REJECTED。")
            updated = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            conn.commit()
            assert updated is not None
            rec = self._row_to_dict(updated)
            rec["idempotent_replay"] = False
            return rec

    def execute_idempotent(
        self,
        approval_id: str,
        executor: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> dict[str, Any]:
        """严格校验 APPROVED 状态并幂等执行修复逻辑。

        - 若状态为 EXECUTED：不调用 executor，直接返回原结果且 idempotent_replay=True，execution_count 保持 1。
        - 若状态为 PENDING / REJECTED：拒绝执行并抛出 PermissionError。
        - 若状态为 APPROVED：执行一次 executor 并原子标记 EXECUTED 且 execution_count=1。
        """
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                raise KeyError(f"未找到审批单: {approval_id}")

            rec = self._row_to_dict(row)
            status = rec["status"]
            if status == "EXECUTED":
                conn.commit()
                return {
                    **rec,
                    "idempotent_replay": True,
                }
            if status == "REJECTED":
                conn.rollback()
                raise PermissionError(f"审批单 {approval_id} 已被拒绝（REJECTED），禁止执行。")
            if status != "APPROVED":
                conn.rollback()
                raise PermissionError(
                    f"审批单 {approval_id} 当前状态为 {status}，必须先通过人工审批（APPROVED）方可执行。"
                )

            # 首次执行修复动作
            result_payload = executor(rec)
            now = _utc_now()
            conn.execute(
                """
                UPDATE approvals
                SET status = 'EXECUTED',
                    execution_count = execution_count + 1,
                    execution_result_json = ?,
                    executed_at = ?
                WHERE approval_id = ? AND status = 'APPROVED' AND execution_count = 0
                """,
                (json.dumps(result_payload, ensure_ascii=False), now, approval_id),
            )
            updated = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
            conn.commit()
            assert updated is not None
            out = self._row_to_dict(updated)
            out["idempotent_replay"] = False
            return out
