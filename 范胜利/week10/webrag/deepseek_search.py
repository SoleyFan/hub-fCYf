# -*- coding: utf-8 -*-
"""DeepSeek 网页搜索 API 客户端。

官方接口：POST https://api.deepseek.com/v1/tools/search
与外部搜索引擎不同，这里只依赖 DeepSeek 的 Bearer 鉴权和 Search API。
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any, Callable

import httpx

from .cache import TTLCache
from .config import Settings
from .models import SearchResult


class SearchAPIError(RuntimeError):
    """DeepSeek Search API 调用失败。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class DeepSeekSearchClient:
    """对 /v1/tools/search 的薄封装，带重试、缓存和可注入 transport（测试用）。"""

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
        self._client_lock = threading.Lock()
        self._cache = TTLCache(settings.cache_ttl, settings.cache_size)
        self._stats_lock = threading.Lock()
        self.api_calls = 0
        self.cache_hits = 0

    # ----------------------------- 生命周期 -----------------------------
    def close(self) -> None:
        with self._client_lock:
            client, self._client = self._client, None
        if client is not None:
            client.close()

    def __enter__(self) -> "DeepSeekSearchClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _get_client(self) -> httpx.Client:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    timeout = httpx.Timeout(self.settings.search_timeout)
                    self._client = httpx.Client(
                        timeout=timeout,
                        transport=self._transport,
                        headers={
                            "User-Agent": "deepseek-webrag/1.0",
                            "Accept": "application/json",
                        },
                    )
        return self._client

    # ----------------------------- 公共接口 -----------------------------
    def search(
        self,
        query: str,
        *,
        count: int | None = None,
        ori_question: str | None = None,
        need_content: bool | None = None,
        localization: str | None = None,
    ) -> list[SearchResult]:
        query = str(query).strip()
        if not query:
            raise SearchAPIError("搜索词不能为空")
        if len(query) > 10_000:
            raise SearchAPIError("搜索词超过 DeepSeek Search API 的 10000 字上限")

        count = self.settings.search_count if count is None else count
        if not 1 <= count <= 50:
            raise SearchAPIError("count 必须在 1 到 50 之间")
        need_content = (
            self.settings.search_need_content if need_content is None else need_content
        )

        cache_key = json.dumps(
            [query, count, ori_question or "", bool(need_content), localization or ""],
            ensure_ascii=False,
        )
        cached = self._cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return [SearchResult.from_api(item, query=query) for item in cached]

        payload: dict[str, Any] = {
            "query": query,
            "count": count,
            "need_content": bool(need_content),
        }
        if ori_question:
            payload["ori_question"] = ori_question[:10_000]
        if localization:
            payload["localization"] = localization

        data = self._post("tools/search", payload)
        raw_results = data.get("results")
        if not isinstance(raw_results, list):
            raise SearchAPIError("Search API 返回格式异常：缺少 results 数组")
        if not raw_results:
            self._cache.set(cache_key, [])
            return []

        # 缓存的原始 dict，不带调用方上下文；读取时再补 query
        self._cache.set(cache_key, raw_results)
        with self._stats_lock:
            self.api_calls += 1
        return [SearchResult.from_api(item, query=query) for item in raw_results]

    # ----------------------------- 内部实现 -----------------------------
    def _endpoint(self, suffix: str) -> str:
        base = self.settings.base_url.rstrip("/")
        if base.endswith("/v1"):
            return f"{base}/{suffix}"
        return f"{base}/v1/{suffix}"

    def _post(self, suffix: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.settings.api_key:
            raise SearchAPIError("未配置 DEEPSEEK_API_KEY，无法调用 DeepSeek Search API")

        url = self._endpoint(suffix)
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Content-Type": "application/json",
        }
        attempts = max(0, int(self.settings.search_retries)) + 1
        last_error: SearchAPIError | None = None

        for attempt in range(attempts):
            try:
                response = self._get_client().post(url, json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_error = SearchAPIError(f"无法连接 DeepSeek Search API：{exc}")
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
                raise SearchAPIError("Search API 返回的不是合法 JSON") from exc
            if not isinstance(data, dict):
                raise SearchAPIError("Search API 返回格式异常：顶层不是 JSON 对象")
            return data

        raise last_error or SearchAPIError("Search API 调用失败")

    @staticmethod
    def _error_from_response(response: httpx.Response) -> SearchAPIError:
        message = f"DeepSeek Search API HTTP {response.status_code}"
        code: str | None = None
        try:
            body = response.json()
            error = body.get("error") if isinstance(body, dict) else None
            if isinstance(error, dict):
                message = str(error.get("message") or message)
                code = error.get("code") or error.get("type")
        except ValueError:
            text = response.text.strip()
            if text:
                message = f"{message}: {text[:300]}"
        hints = {
            401: "请检查 DEEPSEEK_API_KEY 是否有效",
            402: "账户余额不足，请先充值",
            429: "Search API QPS 超限，请稍后重试",
            404: "Search API 不可用，请确认接口地址",
        }
        if response.status_code in hints:
            message = f"{message}（{hints[response.status_code]}）"
        return SearchAPIError(
            message,
            status_code=response.status_code,
            code=str(code) if code else None,
        )
