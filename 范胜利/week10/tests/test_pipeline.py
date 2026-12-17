# -*- coding: utf-8 -*-
import unittest

from webrag.config import Settings
from webrag.deepseek_search import SearchAPIError
from webrag.llm import LLMError
from webrag.models import QueryPlan, SearchResult
from webrag.pipeline import RAGPipeline, RAGError


class FakeSearch:
    def __init__(self, responses=None, errors=None):
        self.responses = responses or {}
        self.errors = errors or {}
        self.calls = []
        self.api_calls = 0

    def search(self, query, *, count=None, ori_question=None, need_content=None):
        self.calls.append((query, count, ori_question, need_content))
        if query in self.errors:
            raise self.errors[query]
        rows = self.responses.get(query, [])
        if rows:
            self.api_calls += 1
        return rows


class FakeLLM:
    def __init__(self, plan=None, answer="这是回答 [1]。", direct="你好。", fail_answer=False):
        self.available = True
        self.plan_result = plan or QueryPlan(
            queries=["DeepSeek 网页搜索", "RAG 检索增强生成"],
            needs_search=True,
            reason="需要检索",
            used_llm=True,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )
        self.answer_text = answer
        self.direct_text = direct
        self.fail_answer = fail_answer
        self.plan_calls = 0
        self.answer_calls = 0

    def plan(self, question, *, max_queries=None):
        self.plan_calls += 1
        return self.plan_result

    def answer(self, question, sources):
        self.answer_calls += 1
        if self.fail_answer:
            raise LLMError("模拟生成失败")
        return self.answer_text, {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
        }

    def direct(self, question):
        return self.direct_text, {
            "prompt_tokens": 5,
            "completion_tokens": 2,
            "total_tokens": 7,
        }


def sample_documents():
    first = SearchResult(
        title="DeepSeek 发布网页搜索 API",
        url="https://example.com/deepseek-search",
        snippet="DeepSeek 提供网页搜索 API。",
        summary="DeepSeek Search API 支持返回标题、链接、摘要和正文。",
        content="DeepSeek 发布网页搜索 API。该接口返回标题、链接、摘要、正文、站点名与发布时间。这段正文用于本地 RAG 召回测试。" * 5,
        site_name="Example",
        published="2026-01-02T03:04:05+00:00",
        authority=3,
        rerank_score=2.4,
        query="DeepSeek 网页搜索",
    )
    second = SearchResult(
        title="RAG 检索增强生成流程",
        url="https://example.com/rag",
        snippet="RAG 包括检索、增强和生成。",
        content="RAG 检索增强生成分为检索、增强、生成三个阶段，适合需要外部知识的问答。这段正文用于 BM25 召回测试。" * 5,
        site_name="Example 2",
        authority=2,
        rerank_score=1.8,
        query="RAG 检索增强生成",
    )
    return [first, second]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            api_key="test-key",
            model="deepseek-flash",
            max_queries=2,
            max_sources=3,
            max_chunks=4,
            max_chunks_per_source=2,
            chunk_size=200,
            chunk_overlap=20,
            cache_ttl=0,
        )

    def test_full_rag_flow(self):
        search = FakeSearch(
            {
                "DeepSeek 网页搜索": sample_documents()[:1],
                "RAG 检索增强生成": sample_documents()[1:],
            }
        )
        llm = FakeLLM(
            answer="DeepSeek 提供网页搜索接口 [1]。RAG 分为检索、增强和生成 [2]。"
        )
        events = []
        pipeline = RAGPipeline(self.settings, search=search, llm=llm)
        result = pipeline.run("DeepSeek 搜索 API 与 RAG 是什么？", progress=events.append)

        self.assertEqual(result.mode, "rag")
        self.assertEqual(result.citations, [1, 2])
        self.assertEqual(len(result.sources), 2)
        self.assertEqual(result.search_api_calls, 2)
        self.assertEqual(result.usage["prompt_tokens"], 110)
        self.assertEqual(result.usage["completion_tokens"], 25)
        self.assertEqual(result.usage["total_tokens"], 135)
        self.assertEqual(
            [step.name for step in result.steps],
            ["plan", "search", "prepare", "retrieve", "generate", "done"],
        )
        self.assertTrue(all(source.cited for source in result.sources))
        self.assertEqual(result.sources[0].authority, 3)
        self.assertEqual(result.sources[0].site_name, "Example")
        self.assertIn("plan", [event["name"] for event in events])
        self.assertEqual(events[-1]["status"], "done")
        self.assertEqual(search.calls[0][2], "DeepSeek 搜索 API 与 RAG 是什么？")

    def test_generation_failure_degrades_to_evidence(self):
        search = FakeSearch(
            {"DeepSeek 网页搜索": sample_documents()[:1], "RAG 检索增强生成": []}
        )
        llm = FakeLLM(fail_answer=True)
        result = RAGPipeline(self.settings, search=search, llm=llm).run("DeepSeek 搜索 API")
        self.assertEqual(result.mode, "retrieval-only")
        self.assertIn("生成失败", result.warning)
        self.assertGreaterEqual(len(result.sources), 1)
        self.assertIn("[1]", result.answer)

    def test_partial_search_failure_continues(self):
        search = FakeSearch(
            {"DeepSeek 网页搜索": sample_documents()[:1]},
            errors={"RAG 检索增强生成": SearchAPIError("模拟单条搜索失败")},
        )
        result = RAGPipeline(
            self.settings, search=search, llm=FakeLLM()
        ).run("DeepSeek 搜索 API")
        self.assertGreaterEqual(len(result.sources), 1)
        search_step = next(step for step in result.steps if step.name == "search")
        self.assertIn("1 条检索式失败", search_step.detail)

    def test_all_search_failures_raise(self):
        search = FakeSearch(
            errors={
                "DeepSeek 网页搜索": SearchAPIError("失败一"),
                "RAG 检索增强生成": SearchAPIError("失败二"),
            }
        )
        with self.assertRaises(SearchAPIError):
            RAGPipeline(self.settings, search=search, llm=FakeLLM()).run("问题")

    def test_empty_evidence_raises(self):
        empty = SearchResult(
            title="空页面",
            url="https://example.com/empty",
            snippet="",
            summary="",
            content="",
        )
        search = FakeSearch({"DeepSeek 网页搜索": [empty]})
        with self.assertRaises(RAGError):
            RAGPipeline(self.settings, search=search, llm=FakeLLM()).run("问题")

    def test_direct_answer_skips_search(self):
        search = FakeSearch()
        plan = QueryPlan(
            queries=[],
            needs_search=False,
            reason="问候不需要联网",
            used_llm=True,
        )
        llm = FakeLLM(plan=plan, direct="你好，我是联网 RAG 助手。")
        result = RAGPipeline(self.settings, search=search, llm=llm).run("你好")
        self.assertEqual(result.mode, "direct")
        self.assertEqual(result.sources, [])
        self.assertEqual(result.search_api_calls, 0)
        self.assertEqual(search.calls, [])
        self.assertEqual(result.answer, "你好，我是联网 RAG 助手。")

    def test_invalid_citation_warns(self):
        search = FakeSearch({"DeepSeek 网页搜索": sample_documents()[:1]})
        result = RAGPipeline(
            self.settings,
            search=search,
            llm=FakeLLM(answer="一个结论 [1]，另一个不存在的来源 [9]。"),
        ).run("问题")
        self.assertEqual(result.citations, [1])
        self.assertIn("不存在的引用编号", result.warning)

    def test_planner_disabled(self):
        search = FakeSearch({"问题": sample_documents()[:1]})
        llm = FakeLLM()
        settings = self.settings.with_overrides(use_planner=False)
        result = RAGPipeline(settings, search=search, llm=llm).run("问题")
        self.assertEqual(llm.plan_calls, 0)
        self.assertEqual(result.search_queries, ["问题"])

    def test_health(self):
        health = RAGPipeline(self.settings, search=FakeSearch(), llm=FakeLLM()).health()
        self.assertTrue(health["ready"])
        self.assertEqual(health["search_provider"], "DeepSeek Search API")
        self.assertTrue(health["search_endpoint"].endswith("/v1/tools/search"))
        self.assertEqual(health["model"], "deepseek-flash")


if __name__ == "__main__":
    unittest.main()
