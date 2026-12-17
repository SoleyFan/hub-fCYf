# -*- coding: utf-8 -*-
import unittest

from webrag.chunking import build_chunks, chunk_text
from webrag.models import SearchResult


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        chunks = chunk_text("DeepSeek 提供网页搜索 API。\n\n这是第二段。", max_chars=200)
        self.assertEqual(len(chunks), 1)
        self.assertIn("网页搜索", chunks[0])

    def test_long_text_respects_limit(self):
        sentence = "DeepSeek 的联网搜索可以返回网页标题、摘要、正文和发布时间。"
        text = "".join(f"{index}. {sentence}" for index in range(200))
        chunks = chunk_text(text, max_chars=260, overlap=30)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(0 < len(chunk) <= 260 for chunk in chunks))
        self.assertTrue(all(chunk.strip() for chunk in chunks))

    def test_long_paragraph_has_overlap(self):
        text = "。".join(f"第{i}段内容说明检索与生成的区别" for i in range(80)) + "。"
        chunks = chunk_text(text, max_chars=150, overlap=30)
        self.assertGreater(len(chunks), 2)
        for left, right in zip(chunks, chunks[1:]):
            self.assertEqual(left[-30:], right[:30])

    def test_empty(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n "), [])

    def test_build_chunks_prefers_content(self):
        document = SearchResult(
            title="标题",
            url="https://example.com/a",
            snippet="短摘要",
            summary="长摘要" * 20,
            content="正文内容。" * 100,
        )
        chunks = build_chunks([document], max_chars=200, overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunk.url == document.url for chunk in chunks))
        self.assertIn("正文内容", chunks[0].text)

    def test_build_chunks_falls_back_to_summary(self):
        document = SearchResult(
            title="标题",
            url="https://example.com/a",
            snippet="短摘要",
            summary="这是一段长摘要。" * 20,
            content="",
        )
        chunks = build_chunks([document], max_chars=1000, overlap=0)
        self.assertEqual(len(chunks), 1)
        self.assertIn("长摘要", chunks[0].text)


if __name__ == "__main__":
    unittest.main()
