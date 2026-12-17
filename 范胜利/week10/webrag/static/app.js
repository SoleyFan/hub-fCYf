/* week10 联网 RAG 控制台：无外部依赖的原生 JS。 */
(function () {
  "use strict";

  const $ = (selector, root) => (root || document).querySelector(selector);

  const dom = {
    form: $("#askForm"),
    input: $("#questionInput"),
    submit: $("#submitBtn"),
    submitLabel: $(".btn-label", $("#submitBtn")),
    charCount: $("#charCount"),
    examples: $("#exampleList"),
    setupNotice: $("#setupNotice"),
    llmBadge: $("#llmBadge"),
    searchBadge: $("#searchBadge"),
    result: $("#resultSection"),
    question: $("#questionText"),
    clear: $("#clearBtn"),
    stageList: $("#stageList"),
    progressTitle: $("#progressTitle"),
    spinner: $("#progressSpinner"),
    answerBody: $("#answerBody"),
    answerMode: $("#answerMode"),
    answerMeta: $("#answerMeta"),
    warning: $("#warningBox"),
    sourcesSection: $("#sourcesSection"),
    sourceList: $("#sourceList"),
    sourceCount: $("#sourceCount"),
    trace: $("#traceDetails"),
    traceQueries: $("#traceQueries"),
    traceList: $("#traceList"),
    traceSummary: $("#traceSummary"),
  };

  const state = {
    health: null,
    ready: false,
    busy: false,
    abortController: null,
    stages: new Map(),
    receivedFinal: false,
    maxChars: 4000,
  };

  /* ------------------------------ 初始化 ------------------------------ */
  async function init() {
    bindEvents();
    updateCounter();
    autoResize();
    await loadHealth();
    const initialQuestion = new URLSearchParams(window.location.search).get("q");
    if (initialQuestion && state.ready) {
      dom.input.value = initialQuestion.trim();
      autoResize();
      updateCounter();
      window.setTimeout(() => startQuestion(dom.input.value), 120);
    }
    dom.input.focus();
  }

  function bindEvents() {
    dom.form.addEventListener("submit", (event) => {
      event.preventDefault();
      startQuestion(dom.input.value);
    });

    dom.input.addEventListener("input", () => {
      autoResize();
      updateCounter();
    });

    dom.input.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
        event.preventDefault();
        startQuestion(dom.input.value);
      }
    });

    dom.examples.addEventListener("click", (event) => {
      const button = event.target.closest(".example");
      if (!button || button.disabled) return;
      dom.input.value = button.dataset.query || "";
      autoResize();
      updateCounter();
      startQuestion(dom.input.value);
    });

    dom.clear.addEventListener("click", clearView);

    dom.answerBody.addEventListener("click", (event) => {
      const cite = event.target.closest(".cite");
      if (!cite) return;
      highlightSource(Number(cite.dataset.cite));
    });
  }

  async function loadHealth() {
    try {
      const response = await fetch("/api/health", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const health = await response.json();
      state.health = health;
      state.ready = Boolean(health.ready);
      state.maxChars = Number(health.max_question_chars) || 4000;
      dom.input.maxLength = state.maxChars;

      renderBadges(health);
      renderExamples(health.examples || []);
      dom.setupNotice.hidden = state.ready;
      dom.submit.disabled = !state.ready;
      dom.input.disabled = !state.ready;
      if (!state.ready) {
        dom.input.placeholder = "请先配置 DEEPSEEK_API_KEY，然后重启服务……";
      }
      updateCounter();
    } catch (error) {
      state.ready = false;
      state.health = null;
      dom.setupNotice.hidden = false;
      dom.submit.disabled = true;
      dom.input.disabled = true;
      dom.llmBadge.className = "badge badge-off";
      $("span:last-child", dom.llmBadge).textContent = "服务不可用";
      dom.searchBadge.className = "badge badge-off";
      $("span:last-child", dom.searchBadge).textContent = "未连接";
    }
  }

  function renderBadges(health) {
    if (health.ready && health.llm_configured) {
      dom.llmBadge.className = "badge badge-ready";
      $("span:last-child", dom.llmBadge).textContent = health.model || "DeepSeek";
    } else if (health.ready) {
      dom.llmBadge.className = "badge badge-muted";
      $("span:last-child", dom.llmBadge).textContent = "仅检索模式";
    } else {
      dom.llmBadge.className = "badge badge-off";
      $("span:last-child", dom.llmBadge).textContent = "未配置 Key";
    }

    if (health.ready) {
      dom.searchBadge.className = "badge badge-ready";
      $("span:last-child", dom.searchBadge).textContent = "DeepSeek Search API";
    } else {
      dom.searchBadge.className = "badge badge-off";
      $("span:last-child", dom.searchBadge).textContent = "Search API 待配置";
    }
  }

  function renderExamples(examples) {
    dom.examples.innerHTML = "";
    examples.forEach((example) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example";
      button.dataset.query = example.query || "";
      button.title = `点击直接提问：${example.query || ""}`;
      button.disabled = !state.ready;

      const label = document.createElement("span");
      label.className = "example-label";
      label.textContent = example.label || "示例";

      const query = document.createElement("span");
      query.className = "example-query";
      query.textContent = example.query || "";

      button.append(label, query);
      dom.examples.appendChild(button);
    });
  }

  function updateCounter() {
    const count = Array.from(dom.input.value).length;
    dom.charCount.textContent = `${count} / ${state.maxChars}`;
  }

  function autoResize() {
    dom.input.style.height = "auto";
    dom.input.style.height = `${Math.min(dom.input.scrollHeight, 360)}px`;
  }

  /* ------------------------------ 提问与流式读取 ------------------------------ */
  function setBusy(busy) {
    state.busy = busy;
    dom.submit.classList.toggle("is-busy", busy);
    dom.submitLabel.textContent = busy ? "检索中…" : "开始检索";
    dom.submit.disabled = busy || !state.ready;
    dom.input.disabled = busy || !state.ready;
    dom.spinner.classList.toggle("is-done", !busy);
  }

  async function startQuestion(rawQuestion) {
    const question = String(rawQuestion || "").trim();
    if (!question || state.busy) {
      if (!question) dom.input.focus();
      return;
    }
    if (!state.ready) {
      dom.setupNotice.hidden = false;
      return;
    }

    resetForQuestion(question);
    state.receivedFinal = false;
    setBusy(true);
    dom.progressTitle.textContent = "正在检索……";

    const controller = new AbortController();
    state.abortController = controller;

    try {
      const response = await fetch("/api/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }),
        signal: controller.signal,
      });

      if (!response.ok) {
        let message = `HTTP ${response.status}`;
        try {
          const payload = await response.json();
          if (payload && payload.error) message = payload.error;
        } catch (_error) {
          /* 保留 HTTP 状态 */
        }
        throw new Error(message);
      }
      if (!response.body) throw new Error("浏览器不支持流式响应");

      const reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let separator = buffer.indexOf("\n\n");
        while (separator !== -1) {
          const block = buffer.slice(0, separator);
          buffer = buffer.slice(separator + 2);
          handleSseBlock(block);
          separator = buffer.indexOf("\n\n");
        }
      }
      buffer += decoder.decode();
      if (buffer.trim()) handleSseBlock(buffer);

      if (!state.receivedFinal && !state.streamError) {
        throw new Error("连接中断：没有收到最终回答");
      }
    } catch (error) {
      if (error && error.name === "AbortError") {
        return;
      }
      showError(error && error.message ? error.message : String(error));
    } finally {
      if (state.abortController === controller) {
        state.abortController = null;
        setBusy(false);
        if (state.receivedFinal) {
          dom.spinner.classList.add("is-done");
        }
      }
    }
  }

  function handleSseBlock(block) {
    let event = "message";
    const dataLines = [];
    block.split("\n").forEach((line) => {
      if (line.startsWith("event:")) {
        event = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    });
    if (!dataLines.length) return;

    let payload;
    try {
      payload = JSON.parse(dataLines.join("\n"));
    } catch (_error) {
      return;
    }

    if (event === "stage") {
      handleStage(payload);
    } else if (event === "final") {
      state.receivedFinal = true;
      renderResult(payload);
    } else if (event === "error") {
      state.streamError = payload.message || "服务端返回错误";
      showError(state.streamError);
    }
  }

  function handleStage(payload) {
    const name = payload.name || `stage-${state.stages.size}`;
    const status = payload.status || "done";
    let entry = state.stages.get(name);

    if (!entry) {
      const item = document.createElement("li");
      item.className = "stage";
      item.dataset.stage = name;

      const marker = document.createElement("span");
      marker.className = "stage-marker";

      const copy = document.createElement("div");
      copy.className = "stage-copy";

      const label = document.createElement("p");
      label.className = "stage-label";

      const detail = document.createElement("p");
      detail.className = "stage-detail";

      const time = document.createElement("span");
      time.className = "stage-time";

      copy.append(label, detail);
      item.append(marker, copy, time);
      dom.stageList.appendChild(item);
      entry = { item, marker, label, detail, time };
      state.stages.set(name, entry);
    }

    entry.item.className = `stage ${status}`;
    entry.label.textContent = payload.label || name;
    entry.detail.textContent = payload.detail || "";
    entry.marker.textContent = status === "done" ? "✓" : status === "error" ? "!" : "•";
    entry.time.textContent =
      typeof payload.duration_ms === "number" && status !== "running"
        ? `${payload.duration_ms} ms`
        : "";

    if (status === "running") {
      dom.progressTitle.textContent = `${payload.label || "检索"}……`;
    } else if (status === "done" && name !== "done") {
      dom.progressTitle.textContent = payload.label || "检索";
    } else if (status === "error") {
      dom.progressTitle.textContent = "检索失败";
    }
  }

  /* ------------------------------ 结果渲染 ------------------------------ */
  function resetForQuestion(question) {
    state.stages.clear();
    state.receivedFinal = false;
    state.streamError = null;
    dom.result.hidden = false;
    dom.question.textContent = question;
    dom.stageList.innerHTML = "";
    dom.answerBody.innerHTML = "";
    dom.answerBody.classList.add("is-empty");
    dom.answerMeta.textContent = "";
    dom.answerMode.textContent = "RAG";
    dom.warning.hidden = true;
    dom.warning.textContent = "";
    dom.sourcesSection.hidden = true;
    dom.sourceList.innerHTML = "";
    dom.sourceCount.textContent = "";
    dom.traceList.innerHTML = "";
    dom.traceQueries.innerHTML = "";
    dom.traceSummary.textContent = "";
    dom.trace.open = false;
    dom.spinner.classList.remove("is-done");
    dom.progressTitle.textContent = "正在检索……";
    document.title = `${question} · 联网 RAG`;
    dom.result.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function renderResult(result) {
    dom.spinner.classList.add("is-done");
    dom.progressTitle.textContent = "检索完成";
    dom.answerBody.classList.remove("is-empty");

    const sources = Array.isArray(result.sources) ? result.sources : [];
    dom.answerBody.innerHTML = markdownToHtml(result.answer || "", sources.length);

    if (result.warning) {
      dom.warning.textContent = result.warning;
      dom.warning.hidden = false;
    } else {
      dom.warning.hidden = true;
    }

    const modeMap = {
      rag: "RAG",
      "retrieval-only": "仅检索",
      direct: "直接回答",
    };
    dom.answerMode.textContent = modeMap[result.mode] || "RAG";

    const meta = [];
    if (result.model) meta.push(result.model);
    meta.push(
      result.search_api_calls > 0
        ? `Search API ${result.search_api_calls} 次`
        : "未调用 Search API",
    );
    meta.push(`${Number(result.elapsed_s || 0).toFixed(2)}s`);
    if (result.usage && result.usage.total_tokens) {
      meta.push(`${Number(result.usage.total_tokens).toLocaleString("zh-CN")} tokens`);
    }
    if (result.mode === "retrieval-only") meta.push("证据模式");
    dom.answerMeta.textContent = meta.join("  ·  ");

    renderSources(sources);
    renderTrace(result);
  }

  function renderSources(sources) {
    dom.sourceList.innerHTML = "";
    if (!sources.length) {
      dom.sourcesSection.hidden = true;
      return;
    }

    dom.sourcesSection.hidden = false;
    const citedCount = sources.filter((source) => source.cited).length;
    dom.sourceCount.textContent = `${sources.length} 个来源 · ${citedCount} 个被引用`;

    sources.forEach((source) => {
      const card = document.createElement("a");
      card.className = `source-card${source.cited ? " is-cited" : ""}`;
      card.dataset.sourceId = String(source.id);
      card.target = "_blank";
      card.rel = "noopener noreferrer";
      card.href = isSafeHttpUrl(source.url) ? source.url : "#";

      const top = document.createElement("div");
      top.className = "source-top";

      const number = document.createElement("span");
      number.className = "source-number";
      number.textContent = `[${String(source.id).padStart(2, "0")}]`;

      top.appendChild(number);
      if (source.cited) {
        const cited = document.createElement("span");
        cited.className = "source-cited";
        cited.textContent = `已引用${source.cited_count > 1 ? ` ×${source.cited_count}` : ""}`;
        top.appendChild(cited);
      }

      const title = document.createElement("h4");
      title.className = "source-title";
      title.textContent = source.title || source.url;

      const domain = document.createElement("p");
      domain.className = "source-domain";
      domain.textContent = source.site_name || hostnameOf(source.url);

      const snippet = document.createElement("p");
      snippet.className = "source-snippet";
      snippet.textContent = source.snippet || "（该来源没有提供摘要）";

      const meta = document.createElement("div");
      meta.className = "source-meta";
      const published = formatDate(source.published);
      if (published) meta.appendChild(metaChip(published));
      if (source.authority >= 0) meta.appendChild(metaChip(`权威性 ${source.authority}/4`));
      if (source.rerank_score) {
        meta.appendChild(metaChip(`相关度 ${Number(source.rerank_score).toFixed(2)}`));
      }

      card.append(top, title, domain, snippet, meta);
      dom.sourceList.appendChild(card);
    });
  }

  function metaChip(text) {
    const span = document.createElement("span");
    span.textContent = text;
    return span;
  }

  function renderTrace(result) {
    const queries = Array.isArray(result.search_queries) ? result.search_queries : [];
    dom.traceQueries.innerHTML = "";
    if (queries.length) {
      queries.forEach((query) => {
        const chip = document.createElement("span");
        chip.className = "query-chip";
        chip.textContent = query;
        dom.traceQueries.appendChild(chip);
      });
    } else {
      const chip = document.createElement("span");
      chip.className = "query-chip";
      chip.textContent = "本次未触发 Search API";
      dom.traceQueries.appendChild(chip);
    }

    dom.traceList.innerHTML = "";
    (result.steps || []).forEach((step, index) => {
      const item = document.createElement("li");
      item.className = "trace-item";

      const number = document.createElement("span");
      number.className = "trace-index";
      number.textContent = String(index + 1).padStart(2, "0");

      const copy = document.createElement("div");
      const label = document.createElement("p");
      label.className = "trace-label";
      label.textContent = step.label || step.name || "";
      const detail = document.createElement("p");
      detail.className = "trace-detail";
      detail.textContent = step.detail || "";
      copy.append(label, detail);

      const ms = document.createElement("span");
      ms.className = "trace-ms";
      ms.textContent = typeof step.duration_ms === "number" ? `${step.duration_ms} ms` : "";

      item.append(number, copy, ms);
      dom.traceList.appendChild(item);
    });

    dom.traceSummary.textContent = `${(result.steps || []).length} 个阶段 · ${Number(
      result.elapsed_s || 0,
    ).toFixed(2)}s`;
  }

  function highlightSource(id) {
    if (!Number.isFinite(id)) return;
    const card = dom.sourceList.querySelector(`[data-source-id="${id}"]`);
    if (!card) return;
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.classList.remove("is-highlighted");
    void card.offsetWidth;
    card.classList.add("is-highlighted");
  }

  function showError(message) {
    dom.spinner.classList.add("is-done");
    dom.progressTitle.textContent = "检索失败";
    dom.answerBody.classList.remove("is-empty");
    dom.answerBody.innerHTML = "";
    const box = document.createElement("div");
    box.className = "error-state";
    box.textContent = message || "请求失败";
    dom.answerBody.appendChild(box);
    dom.warning.hidden = true;
    dom.answerMeta.textContent = "";
    dom.answerMode.textContent = "ERROR";
    dom.sourcesSection.hidden = true;
  }

  function clearView() {
    if (state.abortController) {
      state.abortController.abort();
      state.abortController = null;
    }
    state.busy = false;
    state.receivedFinal = false;
    state.streamError = null;
    state.stages.clear();
    dom.result.hidden = true;
    dom.input.value = "";
    dom.input.disabled = !state.ready;
    dom.submit.disabled = !state.ready;
    dom.submit.classList.remove("is-busy");
    dom.submitLabel.textContent = "开始检索";
    dom.spinner.classList.remove("is-done");
    dom.stageList.innerHTML = "";
    dom.answerBody.innerHTML = "";
    dom.answerBody.classList.remove("is-empty");
    dom.answerMeta.textContent = "";
    dom.warning.hidden = true;
    dom.sourcesSection.hidden = true;
    dom.sourceList.innerHTML = "";
    dom.traceList.innerHTML = "";
    dom.traceQueries.innerHTML = "";
    dom.traceSummary.textContent = "";
    document.title = "联网 RAG · DeepSeek Search API";
    autoResize();
    updateCounter();
    dom.input.focus();
  }

  /* ------------------------------ Markdown ------------------------------ */
  function escapeHtml(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, (character) => {
      return {
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      }[character];
    });
  }

  function renderInline(text, sourceCount) {
    const codeSpans = [];
    // 先把行内代码替换成占位符，避免 **`code`** 这类 Markdown 被切碎。
    const protectedText = String(text == null ? "" : text).replace(/`([^`\n]+)`/g, (_match, code) => {
      const token = `\uE000${codeSpans.length}\uE001`;
      codeSpans.push(code);
      return token;
    });

    let html = escapeHtml(protectedText);
    html = html.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html = html.replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
    html = html.replace(/\[(\d{1,3})\]/g, (match, number) => {
      const id = Number(number);
      if (id >= 1 && id <= sourceCount) {
        return `<button type="button" class="cite" data-cite="${id}" aria-label="查看来源 ${id}" title="查看来源 ${id}">${id}</button>`;
      }
      return match;
    });

    codeSpans.forEach((code, index) => {
      const token = `\uE000${index}\uE001`;
      html = html.split(token).join(`<code>${escapeHtml(code)}</code>`);
    });
    return html;
  }

  function markdownToHtml(markdown, sourceCount) {
    const lines = String(markdown || "")
      .replace(/\r\n?/g, "\n")
      .split("\n");
    const output = [];
    let paragraph = [];
    let listType = null;
    let listItems = [];

    const flushParagraph = () => {
      if (!paragraph.length) return;
      output.push(`<p>${paragraph.map((line) => renderInline(line, sourceCount)).join("<br>")}</p>`);
      paragraph = [];
    };

    const flushList = () => {
      if (!listType) return;
      output.push(
        `<${listType}>${listItems
          .map((item) => `<li>${renderInline(item, sourceCount)}</li>`)
          .join("")}</${listType}>`,
      );
      listType = null;
      listItems = [];
    };

    const flush = () => {
      flushParagraph();
      flushList();
    };

    let index = 0;
    while (index < lines.length) {
      const line = lines[index];

      if (/^```/.test(line.trim())) {
        flush();
        index += 1;
        const code = [];
        while (index < lines.length && !/^```/.test(lines[index].trim())) {
          code.push(lines[index]);
          index += 1;
        }
        if (index < lines.length) index += 1;
        output.push(`<pre><code>${escapeHtml(code.join("\n"))}</code></pre>`);
        continue;
      }

      if (!line.trim()) {
        flush();
        index += 1;
        continue;
      }

      const heading = line.match(/^(#{1,4})\s+(.*)$/);
      if (heading) {
        flush();
        const level = heading[1].length;
        output.push(`<h${level}>${renderInline(heading[2], sourceCount)}</h${level}>`);
        index += 1;
        continue;
      }

      if (/^(-{3,}|\*{3,}|_{3,})$/.test(line.trim())) {
        flush();
        output.push("<hr>");
        index += 1;
        continue;
      }

      const unordered = line.match(/^\s*[-*+]\s+(.*)$/);
      if (unordered) {
        flushParagraph();
        if (listType !== "ul") flushList();
        listType = "ul";
        listItems.push(unordered[1]);
        index += 1;
        continue;
      }

      const ordered = line.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ordered) {
        flushParagraph();
        if (listType !== "ol") flushList();
        listType = "ol";
        listItems.push(ordered[1]);
        index += 1;
        continue;
      }

      const blockquote = line.match(/^\s*>\s?(.*)$/);
      if (blockquote) {
        flush();
        const quoteLines = [];
        while (index < lines.length && /^\s*>\s?/.test(lines[index])) {
          quoteLines.push(lines[index].replace(/^\s*>\s?/, ""));
          index += 1;
        }
        output.push(
          `<blockquote>${quoteLines
            .map((quote) => renderInline(quote, sourceCount))
            .join("<br>")}</blockquote>`,
        );
        continue;
      }

      flushList();
      paragraph.push(line);
      index += 1;
    }

    flush();
    return output.join("\n");
  }

  /* ------------------------------ 工具 ------------------------------ */
  function formatDate(value) {
    if (!value) return "";
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return String(value);
    return new Intl.DateTimeFormat("zh-CN", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(date);
  }

  function hostnameOf(value) {
    if (!value) return "未知站点";
    try {
      return new URL(value).hostname;
    } catch (_error) {
      return value;
    }
  }

  function isSafeHttpUrl(value) {
    if (!value) return false;
    try {
      const url = new URL(value);
      return url.protocol === "http:" || url.protocol === "https:";
    } catch (_error) {
      return false;
    }
  }

  init();
})();
