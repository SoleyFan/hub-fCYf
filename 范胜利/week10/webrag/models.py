# -*- coding: utf-8 -*-
"""数据结构：API 响应、证据片段、来源与最终结果。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class SearchResult:
    """DeepSeek Search API 单条结果，字段名与官方 Schema 对齐。"""

    title: str
    url: str
    snippet: str = ""
    summary: str = ""
    content: str = ""
    site_name: str | None = None
    site_icon: str | None = None
    published: str | None = None
    authority: int = -1
    rerank_score: float = 0.0
    query: str = ""

    @classmethod
    def from_api(cls, payload: dict[str, Any], query: str = "") -> "SearchResult":
        return cls(
            title=str(payload.get("title") or "").strip(),
            url=str(payload.get("url") or "").strip(),
            snippet=str(payload.get("snippet") or "").strip(),
            summary=str(payload.get("summary") or "").strip(),
            content=str(payload.get("content") or "").strip(),
            site_name=payload.get("site_name") or None,
            site_icon=payload.get("site_icon") or None,
            published=payload.get("date") or None,
            authority=_to_int(payload.get("authority"), -1),
            rerank_score=_to_float(payload.get("rerank_score"), 0.0),
            query=query,
        )

    @property
    def readable_text(self) -> str:
        """优先用完整正文；Search API 未返回正文时退回长摘要和短摘要。"""
        if self.content.strip():
            return self.content.strip()
        if self.summary.strip():
            return self.summary.strip()
        return self.snippet.strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    """可供 BM25 召回的网页片段。"""

    id: str
    url: str
    title: str
    text: str
    site_name: str | None = None
    published: str | None = None
    authority: int = -1
    rerank_score: float = 0.0
    query: str = ""
    position: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Source:
    """最终展示给用户、并作为引用编号来源的网页。"""

    id: int
    title: str
    url: str
    snippet: str = ""
    site_name: str | None = None
    published: str | None = None
    authority: int = -1
    rerank_score: float = 0.0
    chunks: list[str] = field(default_factory=list)
    cited: bool = False
    cited_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class QueryPlan:
    queries: list[str] = field(default_factory=list)
    needs_search: bool = True
    reason: str = ""
    used_llm: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Step:
    name: str
    label: str
    detail: str
    duration_ms: int
    status: str = "done"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RagResult:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    citations: list[int] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    search_api_calls: int = 0
    model: str = ""
    thinking: bool = False
    elapsed_s: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    mode: str = "rag"
    warning: str | None = None
    plan: QueryPlan | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "citations": self.citations,
            "steps": [step.to_dict() for step in self.steps],
            "search_queries": self.search_queries,
            "search_api_calls": self.search_api_calls,
            "model": self.model,
            "thinking": self.thinking,
            "elapsed_s": round(self.elapsed_s, 3),
            "usage": self.usage,
            "mode": self.mode,
            "warning": self.warning,
            "plan": self.plan.to_dict() if self.plan else None,
        }


def _to_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
