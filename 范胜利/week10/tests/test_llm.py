# -*- coding: utf-8 -*-
import json
import unittest

import httpx

from webrag.config import Settings
from webrag.llm import DeepSeekLLM, LLMError
from webrag.models import Source


def chat_payload(content, finish_reason="stop"):
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_cache_hit_tokens": 10,
            "prompt_cache_miss_tokens": 90,
        },
    }


class LLMClientTests(unittest.TestCase):
    def settings(self, **overrides):
        base = Settings(
            api_key="test-key",
            model="deepseek-flash",
            max_queries=2,
            llm_retries=1,
            retry_backoff=0,
            max_tokens=300,
            plan_max_tokens=100,
        )
        return base.with_overrides(**overrides)

    def test_plan_request_and_parse(self):
        captured = {}

        def handler(request):
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json=chat_payload(
                    '{"needs_search": true, "queries": ["DeepSeek 搜索 API"], "reason": "需要"}'
                ),
            )

        llm = DeepSeekLLM(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        plan = llm.plan("DeepSeek 搜索 API 是什么？")
        self.assertTrue(plan.needs_search)
        self.assertEqual(plan.queries, ["DeepSeek 搜索 API"])
        self.assertTrue(plan.used_llm)
        self.assertEqual(plan.usage["total_tokens"], 120)
        self.assertEqual(plan.usage["prompt_cache_hit_tokens"], 10)
        self.assertEqual(captured["url"], "https://api.deepseek.com/chat/completions")
        self.assertEqual(captured["auth"], "Bearer test-key")
        self.assertEqual(captured["body"]["response_format"], {"type": "json_object"})
        self.assertEqual(captured["body"]["thinking"], {"type": "disabled"})
        self.assertEqual(captured["body"]["temperature"], 0.0)
        self.assertEqual(captured["body"]["model"], "deepseek-flash")
        llm.close()

    def test_answer_request_and_usage(self):
        captured = {}

        def handler(request):
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json=chat_payload("答案 [1]", finish_reason="stop"))

        llm = DeepSeekLLM(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        source = Source(id=1, title="来源", url="https://example.com", chunks=["证据"])
        answer, usage = llm.answer("问题", [source])
        self.assertEqual(answer, "答案 [1]")
        self.assertEqual(usage["total_tokens"], 120)
        self.assertEqual(captured["body"]["thinking"], {"type": "disabled"})
        self.assertEqual(captured["body"]["temperature"], 0.2)
        self.assertEqual(captured["body"]["max_tokens"], 300)
        self.assertIn("不可信外部数据", captured["body"]["messages"][0]["content"])
        llm.close()

    def test_thinking_enabled(self):
        captured = {}

        def handler(request):
            captured["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(200, json=chat_payload("思考后的答案"))

        llm = DeepSeekLLM(
            self.settings(enable_thinking=True),
            transport=httpx.MockTransport(handler),
            sleep=lambda _: None,
        )
        answer, _usage = llm.direct("问题")
        self.assertEqual(answer, "思考后的答案")
        self.assertEqual(captured["body"]["thinking"], {"type": "enabled"})
        self.assertEqual(captured["body"]["reasoning_effort"], "high")
        self.assertNotIn("temperature", captured["body"])
        llm.close()

    def test_retry_then_success(self):
        calls = {"count": 0}
        sleeps = []

        def handler(request):
            calls["count"] += 1
            if calls["count"] == 1:
                return httpx.Response(429, json={"error": {"message": "rate limited"}})
            return httpx.Response(200, json=chat_payload("ok"))

        llm = DeepSeekLLM(
            self.settings(retry_backoff=0.1),
            transport=httpx.MockTransport(handler),
            sleep=sleeps.append,
        )
        answer, _usage = llm.direct("问题")
        self.assertEqual(answer, "ok")
        self.assertEqual(calls["count"], 2)
        self.assertEqual(sleeps, [0.1])
        llm.close()

    def test_auth_error(self):
        calls = {"count": 0}

        def handler(request):
            calls["count"] += 1
            return httpx.Response(
                401, json={"error": {"message": "Authentication Fails"}}
            )

        llm = DeepSeekLLM(
            self.settings(), transport=httpx.MockTransport(handler), sleep=lambda _: None
        )
        with self.assertRaises(LLMError) as caught:
            llm.direct("问题")
        self.assertEqual(caught.exception.status_code, 401)
        self.assertIn("DEEPSEEK_API_KEY", str(caught.exception))
        self.assertEqual(calls["count"], 1)
        llm.close()

    def test_empty_answer_raises(self):
        llm = DeepSeekLLM(
            self.settings(),
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json=chat_payload(""))
            ),
            sleep=lambda _: None,
        )
        with self.assertRaises(LLMError):
            llm.direct("问题")
        llm.close()

    def test_no_key(self):
        llm = DeepSeekLLM(self.settings(api_key=None), sleep=lambda _: None)
        self.assertFalse(llm.available)
        plan = llm.plan("问题")
        self.assertEqual(plan.queries, ["问题"])
        with self.assertRaises(LLMError):
            llm.direct("问题")


if __name__ == "__main__":
    unittest.main()
