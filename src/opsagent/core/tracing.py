"""结构化 JSONL/JSON Trace 追踪器、路径穿越防护与脱敏工具（兼容可选 LangSmith 开关）。"""

from __future__ import annotations

import json
import os
import re
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import TraceSpan

TRACE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{4,80}$")
SENSITIVE_KEY_RE = re.compile(
    r"(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|secret|password|passwd|authorization|cookie|credential|private[_-]?key)",
    re.IGNORECASE,
)
SECRET_VALUE_RE = re.compile(
    r"(?:sk-[A-Za-z0-9_\-]{8,}|Bearer\s+[A-Za-z0-9._\-]{8,}|(?:api[_-]?key|token|secret|password)\s*[=:]\s*[^\s,;'\"]+)",
    re.IGNORECASE,
)
HOST_PATH_RE = re.compile(
    r"(?:[A-Za-z]:\\[^\s\"'<>|]+|[A-Za-z]:/(?:Users|Windows|Program\s+Files)[^\s\"'<>|]*|/(?:Users|home)/[^\s\"'<>|]+)",
    re.IGNORECASE,
)


def sanitize_trace_string(text: str) -> str:
    """脱敏字符串中的密钥、令牌与本机绝对路径。"""
    cleaned = SECRET_VALUE_RE.sub("[REDACTED]", text)
    cleaned = HOST_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    return cleaned


def sanitize_trace_value(value: Any, *, key_name: str = "") -> Any:
    """递归脱敏 Trace 属性载荷中的敏感字段、密钥文本与本机绝对路径。"""
    if key_name and SENSITIVE_KEY_RE.search(key_name):
        # 保留数值型 token 统计字段（如 tokens_in / tokens_out / token_used / max_token_budget）
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        return "[REDACTED]"

    if isinstance(value, dict):
        return {
            str(k): sanitize_trace_value(v, key_name=str(k))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [sanitize_trace_value(item) for item in value]
    if isinstance(value, str):
        return sanitize_trace_string(value)
    return value


class TraceRecorder:
    """记录单次请求的嵌套 Span，并落盘为 `data/traces/<trace_id>.jsonl`。"""

    def __init__(
        self,
        trace_id: str | None = None,
        traces_dir: Path | None = None,
        settings: Settings | None = None,
        persist: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.trace_id = trace_id or f"tr_{uuid.uuid4().hex[:12]}"
        self.traces_dir = traces_dir or self.settings.traces_dir
        self.persist = persist
        self.spans: list[TraceSpan] = []
        self._stack: list[str] = []
        self.langsmith_enabled = self._detect_langsmith()

    def _detect_langsmith(self) -> bool:
        """检测 LangSmith 开关；未配置 API Key 时安全禁用，绝不报错。"""
        enabled = self.settings.langchain_tracing_v2 or (
            os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"
        )
        api_key = self.settings.langchain_api_key or os.getenv("LANGCHAIN_API_KEY", "")
        return bool(enabled and api_key.strip())

    @property
    def trace_file(self) -> Path:
        return self.traces_dir / f"{self.trace_id}.jsonl"

    @contextmanager
    def span(
        self,
        name: str,
        component: str,
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[TraceSpan]:
        """上下文管理器：自动采集耗时、异常状态与父子关系并落盘。"""
        span_id = f"sp_{uuid.uuid4().hex[:10]}"
        parent_id = self._stack[-1] if self._stack else None
        record = TraceSpan(
            trace_id=self.trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            component=component,
            start_time=datetime.now(timezone.utc).isoformat(),
            attributes=dict(attributes or {}),
        )
        self._stack.append(span_id)
        t0 = time.perf_counter()
        try:
            yield record
        except Exception as exc:  # noqa: BLE001
            record.status = "error"
            record.error_type = type(exc).__name__
            record.attributes["error_message"] = sanitize_trace_string(str(exc)[:300])
            raise
        finally:
            record.latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            record.end_time = datetime.now(timezone.utc).isoformat()
            self._stack.pop()
            self.spans.append(record)
            if self.persist:
                self._append_span(record)

    def _append_span(self, span: TraceSpan) -> None:
        self.traces_dir.mkdir(parents=True, exist_ok=True)
        with self.trace_file.open("a", encoding="utf-8") as fh:
            fh.write(span.model_dump_json() + "\n")

    @classmethod
    def _resolve_safe_trace_path(cls, trace_id: str, traces_dir: Path | None = None) -> Path | None:
        """校验 trace_id 并在 traces_dir 下安全解析 `.jsonl` 或 `.json` 文件（防路径穿越与越界软链）。"""
        if (
            not trace_id
            or "/" in trace_id
            or "\\" in trace_id
            or ".." in trace_id
            or "\x00" in trace_id
            or not TRACE_ID_PATTERN.match(trace_id)
        ):
            raise ValueError(f"非法 trace_id（拒绝路径穿越或非法字符）: {trace_id}")

        base = (traces_dir or get_settings().traces_dir).resolve()
        for ext in (".jsonl", ".json"):
            candidate = base / f"{trace_id}{ext}"
            try:
                st = os.lstat(candidate)
            except OSError:
                continue
            if stat.S_ISLNK(st.st_mode):
                resolved = candidate.resolve()
                if not resolved.is_relative_to(base) or resolved.parent != base:
                    raise ValueError(f"非法 trace_id 路径（越界目录访问已拦截）: {trace_id}")
                if resolved.exists() and resolved.is_file():
                    return resolved
            elif stat.S_ISREG(st.st_mode):
                return candidate
        return None

    @classmethod
    def list_trace_files(cls, traces_dir: Path | None = None) -> list[tuple[str, Path]]:
        """列出 traces_dir 直接子级的合法 `.json`/`.jsonl` 文件（按修改时间倒序，同 ID 优先 .jsonl）。"""
        base = (traces_dir or get_settings().traces_dir).resolve()
        if not base.exists() or not base.is_dir():
            return []

        candidates: list[tuple[int, int, str, Path]] = []
        with os.scandir(base) as it:
            for entry in it:
                name = entry.name
                dot_idx = name.rfind(".")
                if dot_idx <= 0:
                    continue
                ext = name[dot_idx:].lower()
                if ext not in {".jsonl", ".json"}:
                    continue
                stem = name[:dot_idx]
                if not TRACE_ID_PATTERN.match(stem):
                    continue
                try:
                    if entry.is_symlink():
                        resolved = Path(entry.path).resolve()
                        if not resolved.is_file() or not resolved.is_relative_to(base) or resolved.parent != base:
                            continue
                        mtime_ns = resolved.stat().st_mtime_ns
                    else:
                        if not entry.is_file(follow_symlinks=False):
                            continue
                        resolved = base / name
                        mtime_ns = entry.stat(follow_symlinks=False).st_mtime_ns
                except OSError:
                    continue
                candidates.append((mtime_ns, 1 if ext == ".jsonl" else 0, stem, resolved))

        # 按修改时间倒序；同 trace_id 同时存在 .jsonl 与 .json 时优先 .jsonl
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        seen: set[str] = set()
        result: list[tuple[str, Path]] = []
        for _mtime, _prio, tid, path in candidates:
            if tid in seen:
                continue
            seen.add(tid)
            result.append((tid, path))
        return result

    @classmethod
    def load_trace_dicts_from_path(cls, trace_id: str, path: Path) -> list[dict[str, Any]]:
        """从已安全解析的 `.jsonl`/`.json` 路径轻量读取原始 Span 字典列表（避免重复路径校验）。"""
        if path.suffix.lower() == ".jsonl":
            items: list[dict[str, Any]] = []
            with path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        items.append(obj)
            return items

        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw_spans = raw.get("spans")
            if not isinstance(raw_spans, list):
                return []
            default_tid = str(raw.get("trace_id") or trace_id)
        elif isinstance(raw, list):
            raw_spans = raw
            default_tid = trace_id
        else:
            return []

        items = []
        for item in raw_spans:
            if isinstance(item, dict):
                if "trace_id" not in item:
                    item = {**item, "trace_id": default_tid}
                items.append(item)
        return items

    @classmethod
    def load_trace(cls, trace_id: str, traces_dir: Path | None = None) -> list[TraceSpan]:
        """从本地 `.jsonl` 或 `.json` 加载指定 trace_id 的所有 Span（带纵深路径穿越防护）。"""
        path = cls._resolve_safe_trace_path(trace_id, traces_dir=traces_dir)
        if path is None:
            return []
        return [
            TraceSpan.model_validate(item)
            for item in cls.load_trace_dicts_from_path(trace_id, path)
        ]
