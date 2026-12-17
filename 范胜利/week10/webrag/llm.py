# -*- coding: utf-8 -*-
"""DeepSeek Chat Completions HTTP 客户端。

不依赖 OpenAI SDK：Search API 与对话 API 都使用同一套 Bearer 鉴权。
接口：POST {DEEPSEEK_BASE_URL}/chat/completions
"""
from __future__ import annotations

import threading
import time
from typing import Any, Callable

import httpx

from .config import Settings
from .models import QueryPlan, Source
from .prompts import (
    build_answer_messages,
    build_direct_messages,
    build_plan_messages,
    parse_query_plan,
)


class LLMError(RuntimeError):
    """DeepSeek Chat Completions 调用失败。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class DeepSeekLLM:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings
        self._transport = transport
        self._sleep = sleep
        self._client: httpx.Client | None = None
        self._lock = threading.Lock()
        self.plan_calls = 0
        self.answer_calls = 0

    @property
    def available(self) -> bool:
        return self.settings.llm_enabled

    # ----------------------------- 生命周期 -----------------------------
    def close(self) -> None:
        with self._lock:
            client, self._client = self._client, None
        if client is not None:
            client.close()

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            with self._lock:
                if self._client is None:
                    self._client = httpx.Client(
                        timeout=httpx.Timeout(self.settings.llm_timeout),
                        transport=self._transport,
                        headers={
                            "User-Agent": "deepseek-webrag/1.0",
                            "Accept": "application/json",
                        },
                    )
        return self._client

    # ----------------------------- 公共接口 -----------------------------
    def plan(self, question: str, *, max_queries: int | None = None) -> QueryPlan:
        """生成检索计划；失败时回退到原始问题，不阻断 RAG。"""

        max_queries = max_queries or self.settings.max_queries
        if not self.settings.planner_enabled:
            plan = QueryPlan(
                queries=[question.strip()] if question.strip() else [],
                needs_search=True,
                reason="未启用模型规划器，直接检索原始问题",
                used_llm=False,
            )
            return plan

        try:
            content, usage, _finish_reason = self._chat(
                messages=build_plan_messages(question, max_queries=max_queries),
                model=self.settings.planner_model or self.settings.model,
                max_tokens=self.settings.plan_max_tokens,
                temperature=0.0,
                response_format={"type": "json_object"},
                enable_thinking=False,
            )
            self.plan_calls += 1
            plan = parse_query_plan(content, question, max_queries=max_queries)
            plan.used_llm = True
            plan.usage = _usage_to_dict(usage)
            return plan
        except Exception as exc:  # noqa: BLE001 - 规划失败必须降级而不是中断
            return QueryPlan(
                queries=[question.strip()] if question.strip() else [],
                needs_search=True,
                reason="查询规划失败，回退到原始问题",
                used_llm=False,
                error=f"{type(exc).__name__}: {exc}",
            )

    def answer(self, question: str, sources: list[Source]) -> tuple[str, dict[str, Any]]:
        if not self.available:
            raise LLMError("未配置 DEEPSEEK_API_KEY，无法调用生成模型")
        content, usage, _finish_reason = self._chat(
            messages=build_answer_messages(
                question,
                sources,
                max_context_chars=self.settings.max_context_chars,
            ),
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            temperature=self.settings.temperature,
            enable_thinking=self.settings.enable_thinking,
        )
        self.answer_calls += 1
        if not content.strip():
            raise LLMError("模型返回了空回答，可能触发了内容过滤或长度限制")
        return content.strip(), usage

    def direct(self, question: str) -> tuple[str, dict[str, Any]]:
        if not self.available:
            raise LLMError("未配置 DEEPSEEK_API_KEY，无法调用生成模型")
        content, usage, _finish_reason = self._chat(
            messages=build_direct_messages(question),
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            temperature=self.settings.temperature,
            enable_thinking=self.settings.enable_thinking,
        )
        self.answer_calls += 1
        if not content.strip():
            raise LLMError("模型返回了空回答")
        return content.strip(), usage

    # ----------------------------- HTTP 实现 -----------------------------
    def _endpoint(self) -> str:
        return f"{self.settings.base_url.rstrip('/')}/chat/completions"

    def _chat(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        max_tokens: int,
        temperature: float,
        response_format: dict[str, str] | None = None,
        enable_thinking: bool = False,
    ) -> tuple[str, dict[str, Any], str | None]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "thinking": {"type": "enabled" if enable_thinking else "disabled"},
        }
        if enable_thinking:
            payload["reasoning_effort"] = "high"
        else:
            payload["temperature"] = temperature
        if response_format:
            payload["response_format"] = response_format

        data = self._post(payload)
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            message = "模型返回格式异常：缺少 choices"
            error = data.get("error")
            if isinstance(error, dict) and error.get("message"):
                message = str(error["message"])
            raise LLMError(message)

        choice = choices[0] if isinstance(choices[0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content") or ""
        if not isinstance(content, str):
            content = str(content)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        finish_reason = choice.get("finish_reason")
        return content, usage, finish_reason if isinstance(finish_reason, str) else None

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.settings.api_key:
            raise LLMError("未配置 DEEPSEEK_API_KEY，无法调用模型")

        url = self._endpoint()
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        attempts = max(0, int(self.settings.llm_retries)) + 1
        last_error: LLMError | None = None

        for attempt in range(attempts):
            try:
                response = self._get_client().post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_error = LLMError(f"无法连接 DeepSeek 对话接口：{exc}")
                if attempt + 1 < attempts:
                    self._sleep(self.settings.retry_backoff * (2**attempt))
                    continue
                raise last_error from exc

            if response.status_code in {408, 429, 500, 502, 503, 504}:
                last_error = self._error_from_response(response)
                if attempt + 1 < attempts:
                    delay = self.settings.retry_backoff * (2**attempt)
                    retry_after = response.headers.get("Retry-After")
                    if retry_after:
                        try:
                            delay = max(delay, float(retry_after))
                        except ValueError:
                            pass
                    self._sleep(delay)
                    continue
                raise last_error

            if response.status_code >= 400:
                raise self._error_from_response(response)

            try:
                data = response.json()
            except ValueError as exc:
                raise LLMError("DeepSeek 对话接口返回的不是合法 JSON") from exc
            if not isinstance(data, dict):
                raise LLMError("DeepSeek 对话接口返回格式异常")
            if "choices" not in data and data.get("error"):
                error = data.get("error")
                message = (
                    str(error.get("message"))
                    if isinstance(error, dict) and error.get("message")
                    else "DeepSeek 生成失败"
                )
                raise LLMError(message)
            return data

        raise last_error or LLMError("DeepSeek 对话接口调用失败")

    @staticmethod
    def _error_from_response(response: httpx.Response) -> LLMError:
        message = f"DeepSeek 对话接口 HTTP {response.status_code}"
        try:
            body = response.json()
            error = body.get("error") if isinstance(body, dict) else None
            if isinstance(error, dict) and error.get("message"):
                message = str(error["message"])
        except ValueError:
            text = response.text.strip()
            if text:
                message = f"{message}: {text[:300]}"
        hints = {
            401: "请检查 DEEPSEEK_API_KEY 是否有效",
            402: "账户余额不足，请先充值",
            429: "模型请求过于频繁，请稍后重试",
        }
        if response.status_code in hints:
            message = f"{message}（{hints[response.status_code]}）"
        return LLMError(message, status_code=response.status_code)


def _usage_to_dict(usage: Any) -> dict[str, Any]:
    if not isinstance(usage, dict):
        return {}
    wanted = (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    )
    return {key: usage[key] for key in wanted if key in usage}
