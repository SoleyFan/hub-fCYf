# -*- coding: utf-8 -*-
import json
import unittest

import httpx

from webrag.config import Settings
from webrag.deepseek_search import DeepSeekSearchClient, SearchAPIError


def response_payload():
    return {
        "results": [
            {
                "rerank_score": 2.4,
                "title": "DeepSeek 发布网页搜索 API",
                "url": "https://example.com/search",
                "snippet": "短摘要",
                "summary": "长摘要",
                "content": "网页正文，包含完整内容。",
                "site_name": "Example",
                "site_icon": "https://example.com/icon.png",
                "date": "2026-01-02T03:04:05+00:00",
                "authority": 3,
            }
        ]
    }


class SearchClientTests(unittest.TestCase):
    def settings(self, **overrides):
        base = Settings(
            api_key="test-key",
            base_url="https://api.deepseek.com",
            cache_ttl=300,
            search_retries=1,
            retry_backoff=0,
        )
        return base.with_overrides(**overrides)

    def test_request_and_parse(self):
        captured = {}

        def handler(request):
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json=response_payload())

        client = DeepSeekSearchClient(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        results = client.search("DeepSeek 搜索 API", ori_question="DeepSeek 有什么搜索接口？")
        self.assertEqual(len(results), 1)
        result = results[0]
        self.assertEqual(result.title, "DeepSeek 发布网页搜索 API")
        self.assertEqual(result.url, "https://example.com/search")
        self.assertEqual(result.site_name, "Example")
        self.assertEqual(result.published, "2026-01-02T03:04:05+00:00")
        self.assertEqual(result.authority, 3)
        self.assertEqual(result.rerank_score, 2.4)
        self.assertIn("完整内容", result.content)
        self.assertEqual(captured["url"], "https://api.deepseek.com/v1/tools/search")
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertEqual(captured["body"]["query"], "DeepSeek 搜索 API")
        self.assertEqual(captured["body"]["ori_question"], "DeepSeek 有什么搜索接口？")
        self.assertTrue(captured["body"]["need_content"])
        self.assertEqual(captured["body"]["count"], 8)
        self.assertEqual(client.api_calls, 1)
        client.close()

    def test_cache_avoids_duplicate_call(self):
        calls = {"count": 0}

        def handler(request):
            calls["count"] += 1
            return httpx.Response(200, json=response_payload())

        client = DeepSeekSearchClient(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        first = client.search("DeepSeek")
        second = client.search("DeepSeek")
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(calls["count"], 1)
        self.assertEqual(client.cache_hits, 1)
        client.close()

    def test_retry_then_success(self):
        calls = {"count": 0}
        sleeps = []

        def handler(request):
            calls["count"] += 1
            if calls["count"] == 1:
                return httpx.Response(429, json={"error": {"message": "rate limited"}})
            return httpx.Response(200, json=response_payload())

        client = DeepSeekSearchClient(
            self.settings(retry_backoff=0.1),
            transport=httpx.MockTransport(handler),
            sleep=sleeps.append,
        )
        results = client.search("DeepSeek")
        self.assertEqual(len(results), 1)
        self.assertEqual(calls["count"], 2)
        self.assertEqual(sleeps, [0.1])
        client.close()

    def test_auth_error_is_not_retried(self):
        calls = {"count": 0}

        def handler(request):
            calls["count"] += 1
            return httpx.Response(
                401,
                json={
                    "error": {
                        "message": "Authentication Fails",
                        "type": "authentication_error",
                    }
                },
            )

        client = DeepSeekSearchClient(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        with self.assertRaises(SearchAPIError) as caught:
            client.search("DeepSeek")
        self.assertEqual(caught.exception.status_code, 401)
        self.assertIn("DEEPSEEK_API_KEY", str(caught.exception))
        self.assertEqual(calls["count"], 1)
        client.close()

    def test_no_key(self):
        client = DeepSeekSearchClient(
            self.settings(api_key=None), sleep=lambda _: None
        )
        with self.assertRaises(SearchAPIError):
            client.search("DeepSeek")
        client.close()

    def test_validation(self):
        client = DeepSeekSearchClient(
            self.settings(),
            transport=httpx.MockTransport(lambda request: httpx.Response(500)),
            sleep=lambda _: None,
        )
        with self.assertRaises(SearchAPIError):
            client.search("   ")
        with self.assertRaises(SearchAPIError):
            client.search("x", count=0)
        client.close()


if __name__ == "__main__":
    unittest.main()
