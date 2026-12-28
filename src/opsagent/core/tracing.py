"""结构化 JSONL Trace 追踪器（兼容可选 LangSmith 环境变量开关）。"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from opsagent.config import Settings, get_settings
from opsagent.core.schemas import TraceSpan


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
            record.attributes["error_message"] = str(exc)[:300]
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
            fh.write(json.dumps(span.model_dump(), ensure_ascii=False) + "\n")

    @classmethod
    def load_trace(cls, trace_id: str, traces_dir: Path | None = None) -> list[TraceSpan]:
        """从本地 JSONL 加载指定 trace_id 的所有 Span（带纵深路径遍历防护）。"""
        if not trace_id or "/" in trace_id or "\\" in trace_id or ".." in trace_id:
            raise ValueError(f"非法 trace_id（拒绝路径穿越）: {trace_id}")
        base = (traces_dir or get_settings().traces_dir).resolve()
        path = (base / f"{trace_id}.jsonl").resolve()
        if not path.is_relative_to(base) or path.parent != base:
            raise ValueError(f"非法 trace_id 路径（越界目录访问已拦截）: {trace_id}")
        if not path.exists():
            return []
        spans: list[TraceSpan] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    spans.append(TraceSpan.model_validate_json(line))
        return spans
