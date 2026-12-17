# -*- coding: utf-8 -*-
"""把 Search API 返回的正文切成适合 BM25 召回的片段。"""
from __future__ import annotations

import re

_WS_RE = re.compile(r"[ \t\u00a0]+")
_BLANK_RE = re.compile(r"\n\s*\n+")
_SENTENCE_END = "。！？!?；;\n"
_BOUNDARY = "。！？!?；;\n. "


def normalize_text(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WS_RE.sub(" ", text)
    text = _BLANK_RE.sub("\n\n", text)
    return text.strip()


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """按段落聚合，超长段内按句读切分；保证每段不超过 max_chars。

    max_chars 必须 >= 80；overlap 会被限制在 max_chars 的三分之一以内。
    """

    text = normalize_text(text)
    if not text:
        return []
    max_chars = max(80, int(max_chars))
    overlap = min(max(0, int(overlap)), max_chars // 3)

    paragraphs = [part.strip() for part in text.split("\n\n") if part.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for paragraph in paragraphs:
        if len(paragraph) > max_chars:
            flush()
            chunks.extend(_split_long_paragraph(paragraph, max_chars, overlap))
            continue

        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= max_chars:
            current = candidate
        else:
            flush()
            current = paragraph

    flush()

    # 极端情况下（空段落 / 引用）兜底
    return [chunk for chunk in chunks if chunk.strip()]


def _split_long_paragraph(text: str, max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            # 尽量在 60% 之后的句读处断开，避免把一句话拦腰截断
            window_start = start + int(max_chars * 0.6)
            cut = -1
            for index in range(end - 1, window_start - 1, -1):
                if text[index] in _BOUNDARY:
                    cut = index + 1
                    break
            if cut > start:
                end = cut

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= length:
            break

        next_start = end - overlap
        if next_start <= start:
            next_start = end
        # 避免把下一段的重叠窗口停在空白上
        while next_start < length and text[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks


def build_chunks(
    documents: list,
    *,
    max_chars: int = 900,
    overlap: int = 120,
    max_chars_per_document: int = 20_000,
) -> list:
    """把 SearchResult 列表拆成 Chunk 列表。

    优先正文，其次长摘要，最后短摘要。正文过长时按 max_chars_per_document 截断，
    防止单页异常内容挤占整个证据预算。
    """

    from .models import Chunk  # 局部导入，避免循环依赖

    chunks: list[Chunk] = []
    for doc_index, document in enumerate(documents):
        text = document.readable_text
        if not text:
            continue
        if max_chars_per_document and len(text) > max_chars_per_document:
            text = text[:max_chars_per_document].rstrip()
        pieces = chunk_text(text, max_chars=max_chars, overlap=overlap)
        for position, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    id=f"d{doc_index}-p{position}",
                    url=document.url,
                    title=document.title,
                    text=piece,
                    site_name=document.site_name,
                    published=document.published,
                    authority=document.authority,
                    rerank_score=document.rerank_score,
                    query=getattr(document, "query", "") or "",
                    position=position,
                )
            )
    return chunks
