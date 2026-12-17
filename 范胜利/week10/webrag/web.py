# -*- coding: utf-8 -*-
"""零构建 Web 控制台：标准库 HTTP 服务 + 原生 JS，SSE 实时展示检索阶段。"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from .config import Settings
from .pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
INDEX = STATIC / "index.html"
STARTED_AT = time.time()

EXAMPLES = [
    {
        "label": "时效信息",
        "query": "DeepSeek 最新模型有哪些更新？",
        "hint": "DeepSeek Search API + 查询规划",
    },
    {
        "label": "概念解释",
        "query": "RAG 的核心流程是什么？",
        "hint": "检索 → 证据 → 带引用回答",
    },
    {
        "label": "对比分析",
        "query": "DeepSeek Flash 和 DeepSeek V4 Pro 有什么区别？",
        "hint": "多来源证据综合",
    },
    {
        "label": "事实核查",
        "query": "DeepSeek 网页搜索 API 的官方接口地址和计费方式是什么？",
        "hint": "站点与日期限定",
    },
    {
        "label": "开放问题",
        "query": "最近 AI Agent 领域有哪些值得关注的新进展？",
        "hint": "多查询、多来源",
    },
]


class _ClientGone(Exception):
    """浏览器关闭了 SSE 连接。"""


class WebRAGHandler(BaseHTTPRequestHandler):
    server_version = "week10-webrag/1.0"
    protocol_version = "HTTP/1.1"

    pipeline: RAGPipeline
    settings: Settings
    verbose = False

    # ----------------------------- 路由 -----------------------------
    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler 约定的名称
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._serve_file(INDEX, "text/html; charset=utf-8")
            return
        if path.startswith("/static/"):
            self._serve_static(path)
            return
        if path == "/api/health":
            payload = self.pipeline.health()
            payload["uptime_s"] = round(time.time() - STARTED_AT, 1)
            payload["examples"] = EXAMPLES
            self._send_json(payload)
            return
        if path == "/api/examples":
            self._send_json({"examples": EXAMPLES})
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/answer":
            self._handle_answer()
            return
        if path == "/api/stream":
            self._handle_stream()
            return
        self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    # ----------------------------- 回答接口 -----------------------------
    def _handle_answer(self) -> None:
        if not self.settings.api_key:
            self._send_json(
                {"error": "未配置 DEEPSEEK_API_KEY，无法调用 DeepSeek API"},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        try:
            question = self._read_question()
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return
        try:
            result = self.pipeline.run(question)
        except Exception as exc:  # noqa: BLE001
            self._send_json(
                {"error": f"{type(exc).__name__}: {exc}"},
                HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            return
        self._send_json({"ok": True, "result": result.to_dict()})

    def _handle_stream(self) -> None:
        if not self.settings.api_key:
            self._send_json(
                {"error": "未配置 DEEPSEEK_API_KEY，无法调用 DeepSeek API"},
                HTTPStatus.SERVICE_UNAVAILABLE,
            )
            return
        try:
            question = self._read_question()
        except ValueError as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

        def on_progress(event: dict) -> None:
            try:
                self._write_sse("stage", event)
            except (BrokenPipeError, ConnectionResetError) as exc:
                raise _ClientGone from exc

        try:
            result = self.pipeline.run(question, progress=on_progress)
            self._write_sse("final", result.to_dict())
        except _ClientGone:
            return
        except Exception as exc:  # noqa: BLE001
            try:
                self._write_sse(
                    "error", {"message": f"{type(exc).__name__}: {exc}"}
                )
            except (BrokenPipeError, ConnectionResetError):
                pass

    def _read_question(self) -> str:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0:
            raise ValueError("请求体不能为空")
        if length > 64 * 1024:
            raise ValueError("请求体超过 64KB")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("请求必须是 UTF-8 JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("请求体必须是 JSON 对象")
        question = str(payload.get("question") or "").strip()
        if not question:
            raise ValueError("question 不能为空")
        if len(question) > self.settings.max_question_chars:
            raise ValueError(
                f"问题过长，最多 {self.settings.max_question_chars} 个字符"
            )
        return question

    # ----------------------------- 静态文件 -----------------------------
    def _serve_static(self, path: str) -> None:
        name = path[len("/static/") :]
        try:
            target = (STATIC / name).resolve()
            if STATIC.resolve() not in target.parents or not target.is_file():
                raise FileNotFoundError(name)
        except (OSError, FileNotFoundError):
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        content_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if content_type.startswith("text/"):
            content_type += "; charset=utf-8"
        self._serve_file(target, content_type)

    def _serve_file(self, path: Path, content_type: str) -> None:
        try:
            body = path.read_bytes()
        except OSError:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_bytes(body, content_type)

    # ----------------------------- 响应工具 -----------------------------
    def _send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(body, "application/json; charset=utf-8", status)

    def _send_bytes(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _write_sse(self, event: str, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False)
        message = f"event: {event}\ndata: {body}\n\n".encode("utf-8")
        self.wfile.write(message)
        self.wfile.flush()

    def log_message(self, fmt: str, *args: object) -> None:
        if self.verbose:
            super().log_message(fmt, *args)


class WebRAGServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m webrag.web",
        description="week10 联网 RAG Web 控制台",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--model", help="生成模型")
    parser.add_argument("--search-count", type=int, help="每次 Search API 返回条数")
    parser.add_argument("--max-sources", type=int, help="最多来源数")
    parser.add_argument("--max-chunks", type=int, help="最多证据片段数")
    parser.add_argument("--no-planner", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
    if args.no_planner:
        overrides["use_planner"] = False
    if args.no_llm:
        overrides["use_llm"] = False
    if args.thinking:
        overrides["enable_thinking"] = True
    if overrides:
        settings = settings.with_overrides(**overrides)

    pipeline = RAGPipeline(settings)
    WebRAGHandler.pipeline = pipeline
    WebRAGHandler.settings = settings
    WebRAGHandler.verbose = args.verbose

    try:
        server = WebRAGServer((args.host, args.port), WebRAGHandler)
    except OSError as exc:
        print(f"无法启动 Web 服务：{exc}", file=sys.stderr)
        pipeline.close()
        return 1

    url = f"http://{args.host}:{args.port}"
    print(f"week10 联网 RAG 控制台已启动：{url}")
    print(
        f"模型：{settings.model} · 搜索：DeepSeek Search API · "
        f"规划器：{'开' if settings.planner_enabled else '关'}"
    )
    if not settings.api_key:
        print(
            "警告：未配置 DEEPSEEK_API_KEY，页面可以打开但无法检索。"
            "请配置 .env 后重启。",
            file=sys.stderr,
        )
    print("Ctrl+C 退出。")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        server.server_close()
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
