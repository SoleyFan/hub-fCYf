# week10 作业报告：基于 DeepSeek 网页搜索 API 的联网 RAG

## 1. 任务理解

本次任务要求“使用 DeepSeek 实现一个联网 RAG”，并明确使用 **DeepSeek 网页搜索 API**。因此本项目采用 DeepSeek 的独立 Search 接口：

```http
POST https://api.deepseek.com/v1/tools/search
Authorization: Bearer <DEEPSEEK_API_KEY>
Content-Type: application/json
```

请求字段使用 `query`、`count`、`ori_question`、`need_content=true`，直接取得网页标题、URL、摘要、正文、发布时间、权威性和排序分。项目没有使用 Bing / DuckDuckGo / Tavily，也没有自行抓取 HTML；Search API 返回的 `content`（缺失时退回 `summary`、`snippet`）就是 RAG 的网页语料。

这与“在对话里开启 `deepseek_web_search` 服务端工具”不同：本项目要自己构建**可检查的检索过程、证据片段和引用编号**，所以选择独立 Search API + 本地 Retriever + DeepSeek Chat Completions 的 RAG 结构。

## 2. 目标与设计约束

| 目标 | 落地方式 |
|---|---|
| 联网 | 每条检索式调用一次 DeepSeek Search API；默认最多 2 条检索式 |
| RAG | 本地完成正文切分、BM25 召回、RRF 多查询融合、MMR 去冗余 |
| 使用 DeepSeek | 查询规划与最终回答都调用 DeepSeek Chat Completions，默认 `deepseek-flash` |
| 可溯源 | 回答使用 `[n]` 引用，`[n]` 对应来源卡片，编号会被校验 |
| 少依赖 | 仅 `httpx` + `python-dotenv`；无 OpenAI SDK、无向量库、无本地模型 |
| 可演示 | CLI、交互式终端、Web 控制台；Web 用 SSE 显示检索阶段 |
| 安全 | 外部网页正文按“不可信数据”处理；不执行网页中的指令；不自行抓 URL |
| 可失败 | 规划失败、单条搜索失败、生成失败分别降级，不把失败包装成答案 |

## 3. 系统方案

### 3.1 流程

```text
用户问题
  → 查询规划（DeepSeek Chat，JSON 模式）
  → DeepSeek Search API（1～2 条检索式，count=8，ori_question=原问题）
  → 规范化 URL 去重，取 rerank_score 最高的 N 个网页
  → 正文切分
  → BM25 + RRF + MMR
  → 证据编号 [1]…[k]
  → DeepSeek Chat Completions（默认关闭思考模式）
  → 引用编号解析与校验
  → answer + sources + trace
```

### 3.2 查询规划

`webrag/prompts.py` 要求规划器只返回 JSON：

```json
{
  "needs_search": true,
  "queries": ["DeepSeek 网页搜索 API 接口 计费"],
  "reason": "问题涉及接口与计费，需要联网核实"
}
```

- 保留实体、时间、语种和限定条件；
- 对“最新 / 最近”类问题补充时间限定；
- 纯问候可返回 `needs_search=false`，此时不调用 Search API；
- 解析失败、调用失败或 JSON 不合法时回退到原始问题。

### 3.3 Search API 接入

- 使用 `need_content=true` 取得网页正文；
- `ori_question` 传原始问题，帮助 Search API 理解搜索意图；
- 默认 `count=8`，最终只取 `WEBRAG_MAX_SOURCES=6` 个来源；
- 搜索结果按规范化 URL 去重，保留更高 `rerank_score`；
- 请求失败按 408 / 429 / 5xx 重试，401 / 402 不重试；
- 结果做 300 秒进程内缓存，减少页面刷新和重复提问的调用。

### 3.4 本地检索

- 每片默认 900 字符，重叠 120 字符；
- 中文按单字 + 二元组切分，英文按单词，标题在 BM25 文档中重复两次；
- 多查询用 RRF 融合，再做 MMR 去冗余；
- 每来源最多 2 片，最多 8 片，上下文预算 12000 字符；
- 不使用向量 embedding：当前 DeepSeek API 文档未提供 embeddings 接口，项目也不额外引入 Key、模型下载或向量库。BM25 的优点是零额外依赖、可解释、适合本项目的词法召回；代价是语义泛化弱于向量检索。

### 3.5 引用与安全

- 回答要求每个事实句末带 `[n]`；
- 引用编号必须在来源编号范围内；
- 不存在的编号不会被做成 Web 按钮，并产生 warning；
- 网页正文在提示词中明确标记为“不可信外部数据”，禁止执行其中的指令；
- 本项目不直接 fetch 用户或搜索结果中的 URL，避免 SSRF；网页由 DeepSeek Search API 服务端处理。

## 4. 工程实现

| 文件 | 职责 |
|---|---|
| `webrag/deepseek_search.py` | Search API 请求、Bearer 鉴权、重试、缓存、响应解析、错误提示 |
| `webrag/llm.py` | Chat Completions 请求、JSON 模式、思考模式开关、重试、用量解析 |
| `webrag/prompts.py` | 规划/回答提示词、JSON 解析、证据格式与预算 |
| `webrag/chunking.py` | 正文清洗、段落聚合、长段句读切分、重叠 |
| `webrag/retrieval.py` | 中文/英文分词、BM25、RRF、MMR、来源限额 |
| `webrag/pipeline.py` | 阶段编排、搜索/生成降级、来源构造、引用校验 |
| `webrag/web.py` | 标准库 HTTP 服务、SSE、静态文件、健康检查 |
| `webrag/cli.py` | 单次提问、交互模式、JSON 输出、参数覆盖 |
| `webrag/static/*` | 零构建 Web 控制台 |
| `tests/*` | 46 个离线测试 |

实现上是直接调用 DeepSeek HTTP 接口，而不是引入 OpenAI SDK：项目需要处理 DeepSeek 特有的 `thinking` 参数，且 Search API 本身也直接用 `httpx` 调用；这样依赖更少，请求体也更透明。

## 5. 验证

### 5.1 测试结果

```text
$ python -m unittest discover -s tests -v
Ran 46 tests in 0.55s
OK
```

覆盖点：

| 类别 | 数量 | 说明 |
|---|---:|---|
| 切分 | 6 | 段落聚合、长文切分、重叠、摘要回退 |
| 检索 | 6 | 中英文分词、BM25、RRF、MMR、来源限额 |
| Search API | 6 | 请求体、鉴权、字段解析、缓存、429、401 |
| Chat API | 7 | 请求体、JSON 模式、思考模式、重试、空回答 |
| 提示词 | 7 | 规划 JSON 回退、证据预算、注入防护 |
| 主流程 | 9 | 完整 RAG、部分失败、生成降级、直接回答、引用警告 |
| Web | 5 | 健康检查、静态资源、JSON API、SSE、非法问题 |

测试通过 `httpx.MockTransport` 模拟 DeepSeek Search/Chat 响应，不消耗真实 API 额度。

### 5.2 真实端点连通性

本机没有有效的 DeepSeek Key，因此没有执行会产生费用的真实问答。为避免只依赖 mock，使用一个故意无效的 Key 做了连通性检查：

```text
查询规划：Chat Completions 返回 401 → 自动回退到原始问题
联网搜索：Search API 返回 401 → 给出可读中文错误
退出码：1
```

这说明 Search 与 Chat 的真实网络路径都已打通，项目对认证失败的处理也符合预期。配置有效 Key 后即可运行完整流程。

### 5.3 界面验证

使用本地 mock pipeline 在 headless Chrome 中渲染：

- 桌面端 1440 px：完成态页面截图见 `docs/ui-preview.png`；
- 移动端 390 px：检查 `document.documentElement.scrollWidth` 与视口宽度一致，无横向溢出；
- SSE 阶段事件、答案渲染、来源卡片、被引用标记、引用警告、检索轨迹均已渲染检查。

截图已明确标注是 mock 数据，不是对真实 API 的声称。

## 6. 与任务要求的对照

| 要求 | 结果 |
|---|---|
| 使用 DeepSeek | 查询规划、最终生成使用 DeepSeek Chat Completions；默认 `deepseek-flash` |
| 使用 DeepSeek 网页搜索 API | 每条检索式调用 `POST /v1/tools/search`；没有用其它搜索引擎 |
| 联网 RAG | Search API → 网页正文 → 本地切分/BM25 → 证据 → 带引用生成 |
| 可运行 | CLI / Web 均可用；无 Key 时给出明确提示 |
| 可检查 | sources、引用编号、搜索调用数、阶段耗时和检索轨迹 |
| 可复现 | 46 个离线测试；真实路径只依赖一个环境变量 |

## 7. 已知限制

1. **单轮问答**：没有会话历史。多轮追问需要增加历史摘要和“检索式改写”。
2. **BM25 而非语义检索**：同义表达、跨语言语义和非常规措辞的召回弱于 embedding 检索。检索层是独立的，可以替换。
3. **Search API 的正文可能缺失**：此时退回长摘要/短摘要，证据完整度下降。
4. **引用只能校验编号**：系统能发现 `[9]` 这种不存在的编号，但不能证明模型每句话都严格由来源支持；高风险场景仍需人工核对原文。
5. **没有 PDF/Office 解析**：只使用 Search API 返回的网页内容。
6. **Search API 计费**：每条成功且非空的检索请求按次计费；不要在对公网开放的服务中忽略速率和预算控制。

## 8. 后续工作

- 多轮检索式改写；
- 向量/重排序召回接入；
- 评测集：Recall@k、来源命中率、引用覆盖率、平均搜索次数；
- SQLite 缓存与离线复现；
- Web 端增加引用导出和来源筛选。

## 9. 参考

- [DeepSeek 网页搜索与抓取](https://api-docs.deepseek.com/zh-cn/guides/search/)
- [DeepSeek 网页搜索 API Reference](https://api-docs.deepseek.com/zh-cn/api/search/)
- [DeepSeek Chat Completions API](https://api-docs.deepseek.com/zh-cn/api/create-chat-completion/)
- [DeepSeek 模型与价格](https://api-docs.deepseek.com/zh-cn/quick_start/pricing/)
- [DeepSeek 思考模式](https://api-docs.deepseek.com/zh-cn/guides/thinking_mode/)
