# -*- coding: utf-8 -*-
"""命令行入口：单次提问、交互式问答或输出 JSON。"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace

from . import __version__
from .config import Settings
from .models import RagResult
from .pipeline import RAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m webrag",
        description="基于 DeepSeek 网页搜索 API 的联网 RAG",
    )
    parser.add_argument("question", nargs="?", help="要提问的问题；省略时进入交互模式")
    parser.add_argument("--model", help="生成模型，例如 deepseek-flash / deepseek-v4-pro")
    parser.add_argument("--search-count", type=int, help="每次 Search API 返回的条数（1-50）")
    parser.add_argument("--max-sources", type=int, help="最多使用多少个网页来源")
    parser.add_argument("--max-chunks", type=int, help="最多召回多少个证据片段")
    parser.add_argument("--no-llm", action="store_true", help="不调用生成模型，只返回检索证据")
    parser.add_argument("--no-planner", action="store_true", help="不调用查询规划器，直接用原问题检索")
    parser.add_argument("--thinking", action="store_true", help="开启 DeepSeek 思考模式")
    parser.add_argument("--show-chunks", action="store_true", help="打印最终使用的证据片段")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出最终结果")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.search_count is not None:
        overrides["search_count"] = max(1, min(50, args.search_count))
    if args.max_sources is not None:
        overrides["max_sources"] = max(1, args.max_sources)
    if args.max_chunks is not None:
        overrides["max_chunks"] = max(1, args.max_chunks)
    if args.no_llm:
        overrides["use_llm"] = False
    if args.no_planner:
        overrides["use_planner"] = False
    if args.thinking:
        overrides["enable_thinking"] = True
    return replace(settings, **overrides) if overrides else settings


def _progress_printer(json_mode: bool):
    if json_mode:
        return None

    def show(event: dict) -> None:
        status = event.get("status", "done")
        label = event.get("label", "")
        detail = event.get("detail", "")
        if status == "running":
            print(f"  … {label}：{detail}", file=sys.stderr, flush=True)
        elif status == "done":
            duration = event.get("duration_ms")
            suffix = f"（{duration} ms）" if duration is not None else ""
            print(f"  ✓ {label}{suffix}  {detail}", file=sys.stderr)
        elif status == "error":
            print(f"  ✗ {label}：{detail}", file=sys.stderr)

    return show


def print_result(result: RagResult, *, show_chunks: bool = False) -> None:
    print("\nDeepSeek >\n")
    print(result.answer)
    if result.sources:
        print("\n来源")
        for source in result.sources:
            marker = "已引用" if source.cited else "未引用"
            print(f"\n[{source.id}] {source.title}  ·  {marker}")
            print(f"    {source.url}")
            meta = [source.site_name or "", source.published or "发布时间未知"]
            if source.authority >= 0:
                meta.append(f"权威性 {source.authority}/4")
            if source.rerank_score:
                meta.append(f"Search 相关度 {source.rerank_score:.2f}")
            print("    " + " · ".join(item for item in meta if item))
    if show_chunks:
        print("\n证据片段")
        for source in result.sources:
            for index, chunk in enumerate(source.chunks, start=1):
                print(f"\n[{source.id}.{index}] {chunk}")

    if result.warning:
        print(f"\n注意：{result.warning}")
    print(
        "\n—— "
        f"模型 {result.model} · Search API {result.search_api_calls} 次 · "
        f"用时 {result.elapsed_s:.2f}s"
        + (" · 仅检索模式" if result.mode == "retrieval-only" else "")
    )


def answer_once(
    pipeline: RAGPipeline,
    question: str,
    *,
    json_mode: bool = False,
    show_chunks: bool = False,
) -> int:
    try:
        result = pipeline.run(question, progress=_progress_printer(json_mode))
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001
        if json_mode:
            print(
                json.dumps(
                    {"ok": False, "error": f"{type(exc).__name__}: {exc}"},
                    ensure_ascii=False,
                )
            )
        else:
            print(f"\n错误：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    if json_mode:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print_result(result, show_chunks=show_chunks)
    return 0


def interactive(pipeline: RAGPipeline, *, json_mode: bool, show_chunks: bool) -> int:
    print("DeepSeek 联网 RAG（输入问题开始，输入 exit / quit 退出）")
    print("提示：每个问题都会调用 DeepSeek Search API，并按成功请求计费。\n")
    while True:
        try:
            question = input("你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            return 0
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            return 0
        answer_once(pipeline, question, json_mode=json_mode, show_chunks=show_chunks)
        print()


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings_from_args(args)

    if not settings.api_key:
        print(
            "未配置 DEEPSEEK_API_KEY。\n"
            "请复制 .env.example 为 .env 并填入 Key，或执行：\n"
            "  export DEEPSEEK_API_KEY='sk-...'\n"
            "DeepSeek Search API 与对话模型共用这个 Key。",
            file=sys.stderr,
        )
        return 2

    pipeline = RAGPipeline(settings)
    try:
        question = (args.question or "").strip()
        if question:
            return answer_once(
                pipeline,
                question,
                json_mode=args.json,
                show_chunks=args.show_chunks,
            )
        if not sys.stdin.isatty():
            piped = sys.stdin.read().strip()
            if piped:
                return answer_once(
                    pipeline,
                    piped,
                    json_mode=args.json,
                    show_chunks=args.show_chunks,
                )
        return interactive(pipeline, json_mode=args.json, show_chunks=args.show_chunks)
    finally:
        pipeline.close()
