# -*- coding: utf-8 -*-
import json
import threading
import unittest
from urllib.request import Request, urlopen

from webrag.config import Settings
from webrag.models import QueryPlan, SearchResult
from webrag.pipeline import RAGPipeline
from webrag.web import WebRAGHandler, WebRAGServer


class FakeSearch:
    api_calls = 0

    def search(self, query, *, count=None, ori_question=None, need_content=None):
        self.api_calls += 1
        if "网页搜索" in query:
            return [
                SearchResult(
                    title="DeepSeek 网页搜索 API",
                    url="https://example.com/search",
                    snippet="DeepSeek Search API 返回标题、摘要和正文。",
                    content="DeepSeek 网页搜索 API 的接口地址是 /v1/tools/search，返回结构化结果。" * 4,
                    site_name="Example",
                    published="2026-01-02T03:04:05+00:00",
                    authority=3,
                    rerank_score=2.4,
                )
            ]
        return []

    def close(self):
        pass


class FakeLLM:
    available = True

    def plan(self, question, *, max_queries=None):
        return QueryPlan(
            queries=["DeepSeek 网页搜索", "DeepSeek 搜索 API"],
            needs_search=True,
            reason="需要检索",
            used_llm=True,
        )

    def answer(self, question, sources):
        return (
            "DeepSeek 网页搜索 API 的接口地址是 `/v1/tools/search`，返回结构化结果 [1]。",
            {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        settings = Settings(
            api_key="test-key",
            max_queries=2,
            cache_ttl=0,
            chunk_size=200,
            chunk_overlap=20,
        )
        pipeline = RAGPipeline(
            settings,
            search=FakeSearch(),
            llm=FakeLLM(),
        )
        WebRAGHandler.pipeline = pipeline
        WebRAGHandler.settings = settings
        WebRAGHandler.verbose = False
        cls.server = WebRAGServer(("127.0.0.1", 0), WebRAGHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)
        WebRAGHandler.pipeline = None
        WebRAGHandler.settings = None

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def test_health(self):
        with urlopen(self.url("/api/health")) as response:
            data = json.loads(response.read().decode("utf-8"))
        self.assertTrue(data["ready"])
        self.assertEqual(data["model"], "deepseek-flash")
        self.assertEqual(data["search_provider"], "DeepSeek Search API")
        self.assertEqual(data["max_question_chars"], 4000)

    def test_index_and_static(self):
        with urlopen(self.url("/")) as response:
            html = response.read().decode("utf-8")
        self.assertIn("联网 RAG", html)
        self.assertIn("/static/app.js", html)
        with urlopen(self.url("/static/app.js")) as response:
            script = response.read().decode("utf-8")
        self.assertIn("startQuestion", script)

    def test_answer_json(self):
        request = Request(
            self.url("/api/answer"),
            data=json.dumps({"question": "DeepSeek Search API"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            payload = json.loads(response.read().decode("utf-8"))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["result"]["mode"], "rag")
        self.assertEqual(payload["result"]["citations"], [1])
        self.assertIn("/v1/tools/search", payload["result"]["answer"])

    def test_stream_events(self):
        request = Request(
            self.url("/api/stream"),
            data=json.dumps({"question": "DeepSeek Search API"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request) as response:
            body = response.read().decode("utf-8")
        self.assertIn("event: stage", body)
        self.assertIn("event: final", body)
        self.assertIn('"name": "search"', body)
        self.assertIn('"status": "done"', body)

    def test_invalid_question(self):
        request = Request(
            self.url("/api/answer"),
            data=json.dumps({"question": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(Exception) as caught:
            urlopen(request)
        self.assertEqual(getattr(caught.exception, "code", None), 400)


if __name__ == "__main__":
    unittest.main()
