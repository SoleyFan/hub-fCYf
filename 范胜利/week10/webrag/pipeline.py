# -*- coding: utf-8 -*-
"""联网 RAG 主流程：规划 → DeepSeek Search → 切分 → 召回 → 生成 → 引用校验。"""
from __future__ import annotations

import re
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .chunking import build_chunks
from .config import Settings
from .deepseek_search import DeepSeekSearchClient, SearchAPIError
from .llm import DeepSeekLLM, LLMError
from .models import QueryPlan, RagResult, SearchResult, Source, Step
from .retrieval import select_chunks


class RAGError(RuntimeError):
    """RAG 流程无法继续（搜索无结果、无证据等）。"""


ProgressCallback = Callable[[dict[str, Any]], None]
_CITATION_RE = re.compile(r"\[(\d{1,3})\]")


@dataclass
class _StageContext:
    detail: str = ""
    data: dict[str, Any] | None = None


class RAGPipeline:
    def __init__(
        self,
        settings: Settings,
        *,
        search: Any | None = None,
        llm: Any | None = None,
    ) -> None:
        self.settings = settings
        self.search = search if search is not None else DeepSeekSearchClient(settings)
        self.llm = llm if llm is not None else DeepSeekLLM(settings)

    # ----------------------------- 生命周期 -----------------------------
    def close(self) -> None:
        for component in (self.search, self.llm):
            close = getattr(component, "close", None)
            if callable(close):
                close()

    def health(self) -> dict[str, Any]:
        api_key_configured = bool(self.settings.api_key)
        return {
            "ok": True,
            "ready": api_key_configured,
            "api_key_configured": api_key_configured,
            "llm_configured": bool(getattr(self.llm, "available", False)),
            "model": self.settings.model,
            "thinking": self.settings.enable_thinking,
            "planner_enabled": self.settings.planner_enabled,
            "search_provider": "DeepSeek Search API",
            "search_endpoint": _search_endpoint(self.settings.base_url),
            "search_count": self.settings.search_count,
            "max_queries": self.settings.max_queries,
            "max_sources": self.settings.max_sources,
            "max_chunks": self.settings.max_chunks,
            "max_question_chars": self.settings.max_question_chars,
            "version": "1.0.0",
        }

    # ----------------------------- 主流程 -----------------------------
    def run(
        self,
        question: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> RagResult:
        started = time.perf_counter()
        question = str(question or "").strip()
        if not question:
            raise ValueError("问题不能为空")
        if len(question) > self.settings.max_question_chars:
            raise ValueError(
                f"问题过长，最多 {self.settings.max_question_chars} 个字符"
            )

        steps: list[Step] = []
        api_calls_before = int(getattr(self.search, "api_calls", 0))
        usage: dict[str, Any] = {}
        plan: QueryPlan | None = None
        search_queries: list[str] = []

        # 1. 查询规划
        with self._observe(
            steps,
            progress,
            "plan",
            "理解问题",
            "正在分析问题并规划检索式",
        ) as stage:
            if self.settings.planner_enabled and getattr(self.llm, "available", False):
                plan = self.llm.plan(question, max_queries=self.settings.max_queries)
            else:
                plan = QueryPlan(
                    queries=[question],
                    needs_search=True,
                    reason="未启用模型规划器，直接检索原始问题",
                    used_llm=False,
                )
            _merge_usage(usage, plan.usage)
            if not plan.needs_search:
                stage.detail = "判断为无需联网的请求"
            elif plan.used_llm:
                stage.detail = f"{len(plan.queries)} 条检索式 · {plan.reason or '模型规划'}"
            else:
                stage.detail = "使用原始问题检索 · 规划器降级"

        # 纯闲聊 / 无需外部事实：直接回答，不触发 Search API
        if plan is not None and not plan.needs_search:
            with self._observe(
                steps,
                progress,
                "generate",
                "DeepSeek 生成",
                "正在生成回答",
            ) as stage:
                if getattr(self.llm, "available", False):
                    answer, direct_usage = self.llm.direct(question)
                    _merge_usage(usage, direct_usage)
                    stage.detail = f"{self.settings.model} · 直接回答"
                    mode = "direct"
                    warning = None
                else:
                    answer = "未配置 DEEPSEEK_API_KEY，无法生成回答。"
                    stage.detail = "未配置 API Key"
                    mode = "direct"
                    warning = "未配置 DEEPSEEK_API_KEY"
            self._finish(steps, progress, started)
            return RagResult(
                question=question,
                answer=answer,
                steps=steps,
                model=self.settings.model,
                thinking=self.settings.enable_thinking,
                elapsed_s=time.perf_counter() - started,
                usage=usage,
                mode=mode,
                warning=warning,
                plan=plan,
            )

        # 2. DeepSeek 网页搜索 API
        search_queries = list(plan.queries[: self.settings.max_queries]) if plan else [question]
        if not search_queries:
            search_queries = [question]

        with self._observe(
            steps,
            progress,
            "search",
            "DeepSeek 联网搜索",
            "正在调用 DeepSeek Search API",
        ) as stage:
            documents, errors = self._search_all(search_queries, question)
            if not documents:
                if errors:
                    raise errors[-1]
                raise RAGError("DeepSeek Search API 没有返回可用网页")
            documents = _dedupe_results(documents, self.settings.max_sources)
            if not documents:
                raise RAGError("搜索结果去重后为空")
            stage.detail = (
                f"{len(search_queries)} 条检索式 · {len(documents)} 个网页"
                + (f" · {len(errors)} 条检索式失败" if errors else "")
            )

        # 3. 正文切分，构建本地证据库
        with self._observe(
            steps,
            progress,
            "prepare",
            "整理网页正文",
            "正在切分 Search API 返回的正文",
        ) as stage:
            chunks = build_chunks(
                documents,
                max_chars=self.settings.chunk_size,
                overlap=self.settings.chunk_overlap,
                max_chars_per_document=self.settings.max_content_chars,
            )
            if not chunks:
                raise RAGError("搜索到网页，但都没有可用正文或摘要")
            stage.detail = f"{len(documents)} 个网页 → {len(chunks)} 个片段"

        # 4. 本地 BM25 + RRF + MMR 召回
        with self._observe(
            steps,
            progress,
            "retrieve",
            "证据召回",
            "正在从网页片段中挑选最相关证据",
        ) as stage:
            retrieval_queries = [question] + [
                query for query in (plan.queries if plan else []) if query
            ]
            selected = select_chunks(
                chunks,
                retrieval_queries,
                limit=self.settings.max_chunks,
                per_source=self.settings.max_chunks_per_source,
            )
            sources = _build_sources(selected, documents)
            if not sources:
                raise RAGError("没有召回任何证据片段")
            stage.detail = f"召回 {len(selected)} 个片段 / {len(sources)} 个来源"

        # 5. 基于证据生成（无 Key 或生成失败时降级为证据模式）
        warning: str | None = None
        mode = "rag"
        with self._observe(
            steps,
            progress,
            "generate",
            "DeepSeek 生成",
            "正在基于检索证据生成带引用的回答",
        ) as stage:
            if not getattr(self.llm, "available", False):
                answer = _retrieval_only_answer(
                    sources, "未配置 DEEPSEEK_API_KEY"
                )
                warning = "未配置 DEEPSEEK_API_KEY，当前仅展示检索证据"
                mode = "retrieval-only"
                stage.detail = "未配置 API Key · 返回证据模式"
            else:
                try:
                    answer, answer_usage = self.llm.answer(question, sources)
                    _merge_usage(usage, answer_usage)
                    stage.detail = f"{self.settings.model} · 带引用回答"
                except LLMError as exc:
                    answer = _retrieval_only_answer(sources, str(exc))
                    warning = f"生成失败，已降级为证据模式：{exc}"
                    mode = "retrieval-only"
                    stage.detail = "生成失败 · 返回证据模式"

        citations, invalid_ids = _apply_citations(answer, sources)
        warning = _combine_warnings(
            warning,
            _citation_warning(sources, citations, invalid_ids),
        )

        api_calls = max(
            0, int(getattr(self.search, "api_calls", 0)) - api_calls_before
        )
        self._finish(steps, progress, started)
        return RagResult(
            question=question,
            answer=answer,
            sources=sources,
            citations=citations,
            steps=steps,
            search_queries=search_queries,
            search_api_calls=api_calls,
            model=self.settings.model,
            thinking=self.settings.enable_thinking,
            elapsed_s=time.perf_counter() - started,
            usage=usage,
            mode=mode,
            warning=warning,
            plan=plan,
        )

    # ----------------------------- 搜索与证据 -----------------------------
    def _search_all(
        self, queries: list[str], question: str
    ) -> tuple[list[SearchResult], list[Exception]]:
        documents: list[SearchResult] = []
        errors: list[Exception] = []
        for query in queries:
            try:
                rows = self.search.search(
                    query,
                    count=self.settings.search_count,
                    ori_question=question,
                    need_content=self.settings.search_need_content,
                )
            except SearchAPIError as exc:
                errors.append(exc)
                # 鉴权、余额错误对后续查询同样成立，直接停止
                if exc.status_code in {401, 402}:
                    break
                continue
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)
                continue
            documents.extend(rows)
        return documents, errors

    # ----------------------------- 过程观测 -----------------------------
    @contextmanager
    def _observe(
        self,
        steps: list[Step],
        progress: ProgressCallback | None,
        name: str,
        label: str,
        running_detail: str,
    ) -> Iterator[_StageContext]:
        started = time.perf_counter()
        self._notify(
            progress,
            {
                "name": name,
                "label": label,
                "detail": running_detail,
                "status": "running",
            },
        )
        context = _StageContext(detail=running_detail, data={})
        try:
            yield context
        except Exception as exc:
            self._notify(
                progress,
                {
                    "name": name,
                    "label": label,
                    "detail": str(exc),
                    "duration_ms": _ms_since(started),
                    "status": "error",
                },
            )
            raise
        step = Step(
            name=name,
            label=label,
            detail=context.detail or running_detail,
            duration_ms=_ms_since(started),
        )
        steps.append(step)
        self._notify(progress, {**step.to_dict(), "status": "done"})

    def _finish(
        self,
        steps: list[Step],
        progress: ProgressCallback | None,
        started: float,
    ) -> None:
        step = Step(
            name="done",
            label="完成",
            detail="证据、回答与来源已就绪",
            duration_ms=_ms_since(started),
        )
        steps.append(step)
        self._notify(progress, {**step.to_dict(), "status": "done"})

    @staticmethod
    def _notify(progress: ProgressCallback | None, event: dict[str, Any]) -> None:
        if progress is not None:
            progress(event)


# ----------------------------- 纯函数辅助 -----------------------------
def _search_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    return f"{base}/tools/search" if base.endswith("/v1") else f"{base}/v1/tools/search"


def _dedupe_results(results: list[SearchResult], limit: int) -> list[SearchResult]:
    best: dict[str, SearchResult] = {}
    for result in results:
        if not result.url or not result.title:
            continue
        key = _canonical_url(result.url)
        current = best.get(key)
        if current is None:
            best[key] = result
            continue
        # 同一 URL 被不同检索式命中时保留排名更高的一份，并补全缺失正文
        if result.rerank_score > current.rerank_score:
            if not result.content and current.content:
                result.content = current.content
            if not result.summary and current.summary:
                result.summary = current.summary
            best[key] = result
        else:
            if not current.content and result.content:
                current.content = result.content
            if not current.summary and result.summary:
                current.summary = result.summary
    ordered = sorted(
        best.values(),
        key=lambda item: (item.rerank_score, item.authority),
        reverse=True,
    )
    return ordered[: max(1, int(limit))]


def _canonical_url(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), "")
    )


def _build_sources(
    selected: list, documents: list[SearchResult]
) -> list[Source]:
    by_url = {document.url: document for document in documents}
    order: list[str] = []
    grouped: dict[str, list[str]] = {}
    for chunk in selected:
        if chunk.url not in grouped:
            grouped[chunk.url] = []
            order.append(chunk.url)
        grouped[chunk.url].append(chunk.text)

    sources: list[Source] = []
    for url in order:
        document = by_url.get(url)
        chunks = grouped[url]
        if document is None:
            title = chunks[0][:80] if chunks else url
            source = Source(id=len(sources) + 1, title=title, url=url, chunks=chunks)
        else:
            snippet = document.snippet or document.summary[:260]
            source = Source(
                id=len(sources) + 1,
                title=document.title or url,
                url=document.url,
                snippet=snippet,
                site_name=document.site_name,
                published=document.published,
                authority=document.authority,
                rerank_score=document.rerank_score,
                chunks=chunks,
            )
        sources.append(source)
    return sources


def _retrieval_only_answer(sources: list[Source], reason: str) -> str:
    lines = [
        f"> {reason}。当前没有调用 DeepSeek 生成最终归纳，以下只列出检索证据。",
        "",
        "### 检索到的相关网页",
    ]
    for source in sources:
        snippet = source.snippet or (source.chunks[0][:220] if source.chunks else "")
        snippet = " ".join(snippet.split())
        lines.append(f"- **[{source.id}] {source.title}** — {snippet or '（无摘要）'}")
    return "\n".join(lines)


def _apply_citations(answer: str, sources: list[Source]) -> tuple[list[int], list[int]]:
    counts = Counter(int(match.group(1)) for match in _CITATION_RE.finditer(answer))
    valid: list[int] = []
    invalid: list[int] = []
    for source in sources:
        count = counts.get(source.id, 0)
        source.cited = count > 0
        source.cited_count = count
    for number in sorted(counts):
        if 1 <= number <= len(sources):
            valid.append(number)
        else:
            invalid.append(number)
    return valid, invalid


def _citation_warning(
    sources: list[Source], citations: list[int], invalid_ids: list[int]
) -> str | None:
    if not sources:
        return None
    messages = []
    if not citations:
        messages.append("模型回答未包含有效来源编号，请核对原始网页")
    if invalid_ids:
        messages.append(
            "回答包含不存在的引用编号：" + "、".join(f"[{i}]" for i in invalid_ids)
        )
    return "；".join(messages) if messages else None


def _combine_warnings(*warnings: str | None) -> str | None:
    parts = [warning for warning in warnings if warning]
    return "；".join(parts) if parts else None


def _merge_usage(target: dict[str, Any], usage: dict[str, Any] | None) -> None:
    if not usage:
        return
    for key, value in usage.items():
        if isinstance(value, (int, float)) and isinstance(target.get(key), (int, float)):
            target[key] = target[key] + value
        elif isinstance(value, (int, float)):
            target[key] = value
        else:
            target[key] = value


def _ms_since(started: float) -> int:
    return int(round((time.perf_counter() - started) * 1000))
