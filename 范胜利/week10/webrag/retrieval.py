# -*- coding: utf-8 -*-
"""本地证据召回：中文/英文混合分词、BM25、RRF 多查询融合与 MMR 去冗余。"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Iterable, Sequence

from .models import Chunk

_WORD_OR_CJK = re.compile(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff]+")
_CJK_RANGE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "before", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "how", "i", "if", "in", "into", "is", "it", "its", "just", "more",
    "most", "not", "of", "on", "or", "over", "she", "should", "so", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "to", "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your",
    "的", "了", "和", "是", "在", "有", "与", "及", "对", "于", "中", "就",
    "也", "都", "而", "或", "被", "把", "将", "从", "到", "为", "以", "其",
    "之", "等", "这", "那", "吗", "呢", "吧", "啊", "呀", "我", "你", "他",
    "她", "它", "我们", "你们", "他们", "一个", "一种", "这个", "那个",
}


def tokenize(text: str) -> list[str]:
    """英文按词、中文按「单字 + 二元组」切分，无需 jieba。"""

    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    tokens: list[str] = []

    for match in _WORD_OR_CJK.finditer(text):
        piece = match.group(0)
        if _CJK_RANGE.match(piece[0]):
            chars = [char for char in piece if char not in _STOPWORDS]
            tokens.extend(chars)
            tokens.extend(
                chars[index] + chars[index + 1] for index in range(len(chars) - 1)
            )
            continue

        if piece in _STOPWORDS:
            continue
        tokens.append(piece)
        # 轻量英文形态归一：复数，不引入额外依赖
        if len(piece) > 4 and piece.endswith("ies"):
            tokens.append(piece[:-3] + "y")
        elif len(piece) > 3 and piece.endswith("s") and not piece.endswith("ss"):
            tokens.append(piece[:-1])

    return tokens


class BM25Index:
    """经典 Okapi BM25，针对小规模网页语料足够快且可解释。"""

    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.documents = [list(document) for document in documents]
        self.doc_count = len(self.documents)
        self.doc_lengths = [len(document) for document in self.documents]
        self.avg_length = (
            sum(self.doc_lengths) / self.doc_count if self.doc_count else 0.0
        )
        self.term_frequencies = [Counter(document) for document in self.documents]
        self.document_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            self.document_frequencies.update(frequencies.keys())

    def idf(self, term: str) -> float:
        df = self.document_frequencies.get(term, 0)
        return math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: Sequence[str], document_index: int) -> float:
        frequencies = self.term_frequencies[document_index]
        length = self.doc_lengths[document_index] or 1
        score = 0.0
        for term in query_tokens:
            tf = frequencies.get(term, 0)
            if tf <= 0:
                continue
            denominator = tf + self.k1 * (
                1.0 - self.b + self.b * length / (self.avg_length or 1.0)
            )
            score += self.idf(term) * tf * (self.k1 + 1.0) / denominator
        return score

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        query_tokens = tokenize(query)
        if not query_tokens or self.doc_count == 0:
            return []
        scores = [
            (index, self.score(query_tokens, index))
            for index in range(self.doc_count)
        ]
        scores = [(index, score) for index, score in scores if score > 0]
        scores.sort(key=lambda item: item[1], reverse=True)
        return scores[: max(1, top_k)]


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def select_chunks(
    chunks: Sequence[Chunk],
    queries: Iterable[str],
    *,
    limit: int = 8,
    per_source: int = 2,
    diversity: float = 0.7,
) -> list[Chunk]:
    """多查询 RRF 融合 + 按来源限额 + MMR 去冗余。

    返回顺序是最终证据顺序；同一 URL 的片段尽量来自最相关的正文位置。
    """

    if not chunks or limit <= 0:
        return []

    query_list = []
    seen_queries: set[str] = set()
    for query in queries:
        query = str(query or "").strip()
        if query and query not in seen_queries:
            seen_queries.add(query)
            query_list.append(query)
    if not query_list:
        return list(chunks[:limit])

    tokenized = [tokenize(f"{chunk.title}\n{chunk.title}\n{chunk.text}") for chunk in chunks]
    index = BM25Index(tokenized)
    fused_scores: dict[int, float] = defaultdict(float)
    top_k = min(len(chunks), max(30, limit * 8))

    for query in query_list:
        hits = index.search(query, top_k=top_k)
        for rank, (chunk_index, _score) in enumerate(hits, start=1):
            fused_scores[chunk_index] += 1.0 / (60.0 + rank)

    if not fused_scores:
        # 查询词全部未命中时保留少量原文，让生成阶段可以明确回答“证据不足”，
        # 而不是误以为没有搜到任何网页。
        return list(chunks[:limit])

    candidates = sorted(fused_scores, key=lambda item: fused_scores[item], reverse=True)
    candidate_sets = [set(tokens) for tokens in tokenized]
    max_score = max(fused_scores.values()) or 1.0
    selected: list[int] = []
    source_counts: Counter[str] = Counter()

    while candidates and len(selected) < limit:
        best_index: int | None = None
        best_value = float("-inf")

        for chunk_index in candidates:
            source_key = chunks[chunk_index].url
            if per_source > 0 and source_counts[source_key] >= per_source:
                continue
            relevance = fused_scores[chunk_index] / max_score
            redundancy = 0.0
            if selected:
                redundancy = max(
                    _jaccard(candidate_sets[chunk_index], candidate_sets[other])
                    for other in selected
                )
            value = diversity * relevance - (1.0 - diversity) * redundancy
            if value > best_value:
                best_value = value
                best_index = chunk_index

        if best_index is None:
            break
        selected.append(best_index)
        source_counts[chunks[best_index].url] += 1
        candidates.remove(best_index)

    return [chunks[index] for index in selected]
