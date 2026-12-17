# -*- coding: utf-8 -*-
import unittest

from webrag.models import Chunk
from webrag.retrieval import BM25Index, select_chunks, tokenize


def make_chunk(index, url, title, text):
    return Chunk(id=f"c{index}", url=url, title=title, text=text, position=index)


class RetrievalTests(unittest.TestCase):
    def test_tokenize_mixed_chinese_and_english(self):
        tokens = tokenize("DeepSeek 的网页搜索 API 支持 after:2026")
        self.assertIn("deepseek", tokens)
        self.assertIn("网页", tokens)
        self.assertIn("搜索", tokens)
        self.assertIn("api", tokens)
        self.assertIn("2026", tokens)

    def test_bm25_ranks_relevant_chunk(self):
        documents = [
            tokenize("苹果公司发布新款手机"),
            tokenize("DeepSeek 发布网页搜索 API"),
            tokenize("今天杭州天气晴朗"),
        ]
        index = BM25Index(documents)
        hits = index.search("DeepSeek 搜索 API", top_k=3)
        self.assertEqual(hits[0][0], 1)
        self.assertGreater(hits[0][1], 0)

    def test_multi_query_selection(self):
        chunks = [
            make_chunk(0, "https://a.example/1", "DeepSeek 发布", "DeepSeek 发布网页搜索 API。"),
            make_chunk(1, "https://b.example/1", "杭州天气", "杭州今天天气晴朗，气温 20 度。"),
            make_chunk(2, "https://c.example/1", "RAG 流程", "RAG 包括检索、增强和生成三个阶段。"),
        ]
        selected = select_chunks(
            chunks, ["DeepSeek 网页搜索 API", "RAG 检索增强生成"], limit=2, per_source=1
        )
        self.assertEqual(len(selected), 2)
        self.assertEqual({chunk.id for chunk in selected}, {"c0", "c2"})

    def test_per_source_limit(self):
        chunks = [
            make_chunk(0, "https://a.example/1", "DeepSeek", "DeepSeek 搜索 API 第一段"),
            make_chunk(1, "https://a.example/1", "DeepSeek", "DeepSeek 搜索 API 第二段"),
            make_chunk(2, "https://a.example/1", "DeepSeek", "DeepSeek 搜索 API 第三段"),
        ]
        selected = select_chunks(chunks, ["DeepSeek 搜索"], limit=3, per_source=1)
        self.assertEqual(len(selected), 1)

    def test_no_lexical_hit_keeps_fallback_chunks(self):
        chunks = [make_chunk(0, "https://a.example/1", "文档", "完全无关的正文")]
        selected = select_chunks(chunks, ["zzz-unknown-term"], limit=2)
        self.assertEqual(len(selected), 1)

    def test_empty_query_or_chunks(self):
        self.assertEqual(select_chunks([], ["x"]), [])
        chunks = [make_chunk(0, "https://a.example/1", "文档", "正文")]
        self.assertEqual(select_chunks(chunks, [], limit=0), [])
        self.assertEqual(select_chunks(chunks, [], limit=1)[0].id, "c0")


if __name__ == "__main__":
    unittest.main()
