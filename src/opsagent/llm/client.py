"""OpenAI 兼容异步大模型客户端（支持指数退避重试、超时控制、主备模型降级与 DashScope 兼容）。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI, OpenAI

from opsagent.config import Settings, get_settings

_CODE_FENCE_HEAD_RE = re.compile(r"^```(?:json)?\s*", flags=re.IGNORECASE)
_CODE_FENCE_TAIL_RE = re.compile(r"\s*```$")
_JSON_OBJ_RE = re.compile(r"\{.*\}", flags=re.DOTALL)


def extract_json_object(raw: str) -> dict[str, Any]:
    """从大模型文本中稳健提取 JSON 对象（兼容 ```json 包裹或前后说明文字）。"""
    text = raw.strip()
    if text.startswith("```"):
        text = _CODE_FENCE_HEAD_RE.sub("", text)
        text = _CODE_FENCE_TAIL_RE.sub("", text).strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = _JSON_OBJ_RE.search(text)
    if m:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict):
            return obj
    raise ValueError("未能从模型输出中解析合法 JSON 对象")


@dataclass
class LLMResponse:
    """统一模型响应结构。"""

    content: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    degraded: bool = False
    degrade_reason: str | None = None


class LLMClient:
    """OpenAI 兼容接口封装，自动兼容 OPENAI_API_KEY 与 DASHSCOPE_API_KEY。"""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client: AsyncOpenAI | None = None
        self._sync_client: OpenAI | None = None

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            api_key = self.settings.effective_api_key()
            if not api_key:
                raise RuntimeError("未配置 OPENAI_API_KEY 或 DASHSCOPE_API_KEY，无法进入 live 模式。")
            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=self.settings.effective_base_url(),
                timeout=self.settings.llm_timeout_sec,
            )
        return self._client

    def _get_sync_client(self) -> OpenAI:
        if self._sync_client is None:
            api_key = self.settings.effective_api_key()
            if not api_key:
                raise RuntimeError("未配置 OPENAI_API_KEY 或 DASHSCOPE_API_KEY，无法进入 live 模式。")
            self._sync_client = OpenAI(
                api_key=api_key,
                base_url=self.settings.effective_base_url(),
                timeout=self.settings.llm_timeout_sec,
            )
        return self._sync_client

    def _model_candidates(self) -> list[str]:
        models = [self.settings.llm_model]
        if (
            self.settings.llm_fallback_model
            and self.settings.llm_fallback_model != self.settings.llm_model
        ):
            models.append(self.settings.llm_fallback_model)
        return models

    @staticmethod
    def _build_chat_kwargs(
        model_name: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format is not None:
            kwargs["response_format"] = response_format
        return kwargs

    @staticmethod
    def _to_llm_response(
        resp: Any,
        *,
        model_name: str,
        degraded: bool,
        degrade_reason: str | None,
    ) -> LLMResponse:
        content = (resp.choices[0].message.content or "").strip()
        usage = getattr(resp, "usage", None)
        return LLMResponse(
            content=content,
            model=model_name,
            tokens_in=int(getattr(usage, "prompt_tokens", 0) or 0),
            tokens_out=int(getattr(usage, "completion_tokens", 0) or 0),
            degraded=degraded,
            degrade_reason=degrade_reason,
        )

    def chat_sync(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """同步版本的指数退避重试与主备模型降级对话请求（避免事件循环嵌套冲突）。"""
        client = self._get_sync_client()
        last_error: Exception | None = None

        for idx, model_name in enumerate(self._model_candidates()):
            degraded = idx > 0
            degrade_reason = (
                f"primary_model_failed:{type(last_error).__name__}"
                if degraded and last_error
                else None
            )
            for attempt in range(self.settings.llm_max_retries + 1):
                try:
                    kwargs = self._build_chat_kwargs(
                        model_name, messages, temperature, max_tokens, response_format
                    )
                    resp = client.chat.completions.create(**kwargs)
                    return self._to_llm_response(
                        resp,
                        model_name=model_name,
                        degraded=degraded,
                        degrade_reason=degrade_reason,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if response_format is not None and "response_format" in str(exc).lower():
                        response_format = None
                        continue
                    if attempt < self.settings.llm_max_retries:
                        time.sleep(0.4 * (2**attempt))

        raise RuntimeError(f"主备模型同步调用均失败: {last_error}") from last_error

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        """带指数退避与主备模型降级的异步对话请求。"""
        client = self._get_client()
        last_error: Exception | None = None

        for idx, model_name in enumerate(self._model_candidates()):
            degraded = idx > 0
            degrade_reason = (
                f"primary_model_failed:{type(last_error).__name__}"
                if degraded and last_error
                else None
            )
            for attempt in range(self.settings.llm_max_retries + 1):
                try:
                    kwargs = self._build_chat_kwargs(
                        model_name, messages, temperature, max_tokens, response_format
                    )
                    resp = await asyncio.wait_for(
                        client.chat.completions.create(**kwargs),
                        timeout=self.settings.llm_timeout_sec,
                    )
                    return self._to_llm_response(
                        resp,
                        model_name=model_name,
                        degraded=degraded,
                        degrade_reason=degrade_reason,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    if response_format is not None and "response_format" in str(exc).lower():
                        response_format = None
                        continue
                    if attempt < self.settings.llm_max_retries:
                        await asyncio.sleep(0.4 * (2**attempt))

        raise RuntimeError(f"主备模型调用均失败: {last_error}") from last_error
