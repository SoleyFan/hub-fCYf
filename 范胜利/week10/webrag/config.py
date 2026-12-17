# -*- coding: utf-8 -*-
"""运行配置：全部来自环境变量，便于 CLI、Web 与测试共用。"""
from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # 可选依赖：没有 python-dotenv 时仍可只用环境变量运行
    from dotenv import load_dotenv

    # 先加载项目根目录的 .env；系统环境变量优先级更高
    load_dotenv(PROJECT_ROOT / ".env", override=False)
except ImportError:  # pragma: no cover - 仅取决于运行环境
    pass


def _env_str(name: str, default: str = "") -> str:
    value = os.getenv(name)
    return default if value is None else value.strip()


def _env_optional(name: str) -> str | None:
    value = _env_str(name)
    return value or None


def _env_int(name: str, default: int) -> int:
    raw = _env_str(name, str(default))
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = _env_str(name, str(default))
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = _env_str(name, "1" if default else "0").lower()
    return raw in {"1", "true", "yes", "on", "y"}


@dataclass(frozen=True)
class Settings:
    """不可变配置对象。CLI 用 dataclasses.replace 做单次覆盖。"""

    # DeepSeek 凭证与接口
    api_key: str | None = None
    base_url: str = "https://api.deepseek.com"

    # 生成模型。DeepSeek 当前文档中的模型名为 deepseek-flash / deepseek-v4-pro。
    model: str = "deepseek-flash"
    planner_model: str | None = None
    enable_thinking: bool = False
    temperature: float = 0.2
    max_tokens: int = 1600
    plan_max_tokens: int = 500
    use_llm: bool = True
    use_planner: bool = True
    llm_timeout: float = 180.0
    llm_retries: int = 2

    # DeepSeek 网页搜索 API（/v1/tools/search）
    search_count: int = 8
    search_need_content: bool = True
    max_queries: int = 2
    max_sources: int = 6
    max_content_chars: int = 20_000
    search_timeout: float = 60.0
    search_retries: int = 2
    retry_backoff: float = 1.0

    # 本地 RAG：切分、召回与证据预算
    chunk_size: int = 900
    chunk_overlap: int = 120
    max_chunks: int = 8
    max_chunks_per_source: int = 2
    max_context_chars: int = 12_000

    # 运行保护与缓存
    max_question_chars: int = 4000
    cache_ttl: int = 300
    cache_size: int = 64

    @property
    def llm_enabled(self) -> bool:
        """是否启用了 DeepSeek 对话模型。没有 Key 时降级为检索模式。"""
        return bool(self.api_key) and self.use_llm

    @property
    def search_enabled(self) -> bool:
        """Search API 与对话 API 共用同一个 Key。"""
        return bool(self.api_key)

    @property
    def planner_enabled(self) -> bool:
        return self.llm_enabled and self.use_planner

    def with_overrides(self, **overrides: Any) -> "Settings":
        return replace(self, **overrides) if overrides else self

    @classmethod
    def from_env(cls) -> "Settings":
        model = _env_str("DEEPSEEK_MODEL", "deepseek-flash")
        return cls(
            api_key=_env_optional("DEEPSEEK_API_KEY"),
            base_url=_env_str("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/"),
            model=model,
            planner_model=_env_optional("DEEPSEEK_PLANNER_MODEL"),
            enable_thinking=_env_bool("DEEPSEEK_THINKING", False),
            temperature=_env_float("DEEPSEEK_TEMPERATURE", 0.2),
            max_tokens=_env_int("DEEPSEEK_MAX_TOKENS", 1600),
            plan_max_tokens=_env_int("DEEPSEEK_PLAN_MAX_TOKENS", 500),
            use_llm=_env_bool("WEBRAG_USE_LLM", True),
            use_planner=_env_bool("WEBRAG_USE_PLANNER", True),
            llm_timeout=_env_float("DEEPSEEK_LLM_TIMEOUT", 180.0),
            llm_retries=_env_int("DEEPSEEK_LLM_RETRIES", 2),
            search_count=_env_int("DEEPSEEK_SEARCH_COUNT", 8),
            search_need_content=_env_bool("DEEPSEEK_SEARCH_NEED_CONTENT", True),
            max_queries=_env_int("WEBRAG_MAX_QUERIES", 2),
            max_sources=_env_int("WEBRAG_MAX_SOURCES", 6),
            max_content_chars=_env_int("WEBRAG_MAX_CONTENT_CHARS", 20_000),
            search_timeout=_env_float("DEEPSEEK_SEARCH_TIMEOUT", 60.0),
            search_retries=_env_int("DEEPSEEK_SEARCH_RETRIES", 2),
            retry_backoff=_env_float("DEEPSEEK_RETRY_BACKOFF", 1.0),
            chunk_size=_env_int("WEBRAG_CHUNK_SIZE", 900),
            chunk_overlap=_env_int("WEBRAG_CHUNK_OVERLAP", 120),
            max_chunks=_env_int("WEBRAG_MAX_CHUNKS", 8),
            max_chunks_per_source=_env_int("WEBRAG_MAX_CHUNKS_PER_SOURCE", 2),
            max_context_chars=_env_int("WEBRAG_MAX_CONTEXT_CHARS", 12_000),
            max_question_chars=_env_int("WEBRAG_MAX_QUESTION_CHARS", 4000),
            cache_ttl=_env_int("WEBRAG_CACHE_TTL", 300),
            cache_size=_env_int("WEBRAG_CACHE_SIZE", 64),
        )
