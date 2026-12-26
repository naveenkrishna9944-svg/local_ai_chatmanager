(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    model: "",
    settings: { temperature: 0.7, num_ctx: 4096, history_budget: 3584 },
    context: { used: 0, budget: 3584, num_ctx: 4096, exchanges: 0, summary: "" },
    tools: [],
    streaming: false,
    abortController: null,
    token: sessionStorage.getItem("assistant_token") || "",
    searchTimer: null,
    voiceEnabled: localStorage.getItem("gemma_voice_enabled") === "true",
    recognition: null,
    listening: false,
    recognitionManualStop: false,
    voiceFinalText: "",
    voiceInterimText: "",
    voiceBaseText: "",
    speechBuffer: "",
    streamedSpeech: false,
  };

  // --- Theme ---------------------------------------------------------------
  function initTheme() {
    const saved = localStorage.getItem("gemma_theme");
    const theme = saved || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    applyTheme(theme);
  }

  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("gemma_theme", theme);
    $("theme-btn").textContent = theme === "dark" ? "Light" : "Dark";
  }

  // --- Voice ---------------------------------------------------------------
  function updateVoiceButton() {
    const button = $("voice-btn");
    if (!("speechSynthesis" in window)) {
      button.textContent = "Voice unavailable";
      button.disabled = true;
      button.title = "Spoken replies are not supported by this browser";
      button.setAttribute("aria-pressed", "false");
      state.voiceEnabled = false;
      return;
    }
    button.textContent = state.voiceEnabled ? "Voice on" : "Voice off";
    button.disabled = false;
    button.title = "Toggle spoken replies";
    button.setAttribute("aria-pressed", state.voiceEnabled ? "true" : "false");
  }

  function speechText(text) {
    return String(text || "")
      .replace(/```[\w-]*\n?([\s\S]*?)```/g, "$1")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/[#*_>\[\]()]/g, "")
      .replace(/\n{2,}/g, ". ")
      .replace(/\s+/g, " ")
      .trim();
  }

  function speakText(text) {
    if (!("speechSynthesis" in window)) return;
    window.speechSynthesis.cancel();
    const plainText = speechText(text);
    if (!plainText) return;
    const utterance = new SpeechSynthesisUtterance(plainText);
    utterance.lang = "en-US";
    utterance.rate = 1;
    window.speechSynthesis.speak(utterance);
  }

  function queueSpeechText(text) {
    if (!("speechSynthesis" in window)) return;
    const plainText = speechText(text);
    if (!plainText) return;
    const utterance = new SpeechSynthesisUtterance(plainText);
    utterance.lang = "en-US";
    utterance.rate = 1;
    window.speechSynthesis.speak(utterance);
  }

  function speakChunk(text) {
    if (!state.voiceEnabled || !("speechSynthesis" in window)) return;
    state.streamedSpeech = true;
    state.speechBuffer += String(text || "");
    const boundary = state.speechBuffer.search(/[.!?,;:\n]/);
    if (boundary >= 0) {
      const complete = state.speechBuffer.slice(0, boundary + 1).trim();
      state.speechBuffer = state.speechBuffer.slice(boundary + 1).trim();
      if (complete) queueSpeechText(complete);
      return;
    }
    const words = state.speechBuffer.split(/\s+/).filter(Boolean);
    if (words.length >= 8) {
      const complete = words.slice(0, -2).join(" ");
      state.speechBuffer = words.slice(-2).join(" ");
      if (complete) queueSpeechText(complete);
    }
  }

  function flushSpeech() {
    if (!state.voiceEnabled || !("speechSynthesis" in window)) {
      state.speechBuffer = "";
      return;
    }
    const text = state.speechBuffer.trim();
    state.speechBuffer = "";
    if (text) queueSpeechText(text);
  }

  function setListening(listening) {
    state.listening = listening;
    const mic = $("mic-btn");
    mic.classList.toggle("listening", listening);
    mic.textContent = listening ? "Stop" : "Mic";
    mic.title = listening ? "Stop voice input" : "Start voice input";
  }

  function initVoice() {
    updateVoiceButton();

    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!Recognition || window.isSecureContext === false) {
      $("mic-btn").disabled = true;
      $("mic-btn").textContent = "Mic unavailable";
      $("mic-btn").title = window.isSecureContext === false
        ? "Voice input requires localhost or HTTPS"
        : "Voice input is not supported by this browser";
      return;
    }

    state.recognition = new Recognition();
    state.recognition.continuous = true;
    state.recognition.interimResults = true;
    state.recognition.lang = localStorage.getItem("gemma_voice_lang") || navigator.language || "en-US";
    state.recognition.maxAlternatives = 3;

    state.recognition.onstart = () => {
      state.voiceBaseText = $("chat-input").value.trim();
      state.voiceFinalText = "";
      state.voiceInterimText = "";
      setListening(true);
    };
    state.recognition.onend = () => {
      if (state.recognitionManualStop) {
        setListening(false);
        return;
      }
      try {
        state.recognition.start();
      } catch (_) {
        setListening(false);
      }
    };
    state.recognition.onerror = (event) => {
      if (["aborted", "no-speech"].includes(event.error)) return;
      state.recognitionManualStop = true;
      setListening(false);
      if (event.error !== "aborted" && event.error !== "no-speech") {
        $("chat-input").placeholder = `Voice input unavailable: ${event.error}`;
      }
    };
    state.recognition.onresult = (event) => {
      let finalTranscript = "";
      let interimTranscript = "";
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const result = event.results[i];
        const transcript = result[0] ? result[0].transcript : "";
        if (result.isFinal) {
          finalTranscript += `${transcript} `;
        } else {
          interimTranscript += `${transcript} `;
        }
      }
      if (finalTranscript.trim()) {
        state.voiceFinalText = [state.voiceFinalText, finalTranscript.trim()].filter(Boolean).join(" ");
      }
      state.voiceInterimText = interimTranscript.trim();
      const transcript = [state.voiceFinalText, state.voiceInterimText].filter(Boolean).join(" ");
      $("chat-input").value = [state.voiceBaseText, transcript].filter(Boolean).join(" ");
      $("chat-input").style.height = "auto";
      $("chat-input").style.height = `${Math.min($("chat-input").scrollHeight, 160)}px`;
    };
  }

  // --- API Helpers ---------------------------------------------------------
  function authHeaders(extra = {}) {
    const headers = { ...extra };
    if (state.token) {
      headers["Authorization"] = `Bearer ${state.token}`;
    }
    return headers;
  }

  async function apiFetch(url, opts = {}) {
    const res = await fetch(url, {
      ...opts,
      headers: authHeaders(opts.headers || {}),
    });
    if (res.status === 401) {
      showAuthModal();
      throw new Error("Authentication required");
    }
    return res;
  }

  function showAuthModal() {
    $("auth-modal").classList.remove("hidden");
    $("auth-token-input").focus();
  }

  // --- Safe Markdown Renderer ----------------------------------------------
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function renderMarkdown(text) {
    const raw = String(text || "");
    const codeBlocks = [];
    // Extract fenced code blocks before inline formatting
    let safe = raw.replace(/```([\w-]*)\r?\n([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const escaped = escapeHtml(code.replace(/\n$/, ""));
      codeBlocks.push(
        `<pre><button class="copy-code-btn" type="button">Copy</button><code>${escaped}</code></pre>`
      );
      return `\u0000CODEBLOCK_${idx}\u0000`;
    });

    safe = escapeHtml(safe);

    // Inline code
    safe = safe.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    // Bold & italic
    safe = safe.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/(^|[^\*])\*([^*\n]+)\*/g, "$1<em>$2</em>");

    // Block-level paragraphs / headings / lists
    const lines = safe.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      if (line.includes("\u0000CODEBLOCK_")) {
        closeLists();
        out.push(line);
        continue;
      }
      const h = line.match(/^(#{1,3})\s+(.*)$/);
      if (h) {
        closeLists();
        const lvl = h[1].length;
        out.push(`<h${lvl}>${h[2]}</h${lvl}>`);
        continue;
      }
      const ul = line.match(/^\s*[-*]\s+(.*)$/);
      if (ul) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${ul[1]}</li>`);
        continue;
      }
      const ol = line.match(/^\s*\d+\.\s+(.*)$/);
      if (ol) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${ol[1]}</li>`);
        continue;
      }
      closeLists();
      if (!line.trim()) {
        out.push("");
      } else {
        out.push(`<p>${line}</p>`);
      }
    }
    closeLists();

    let html = out.join("\n");
    html = html.replace(/\u0000CODEBLOCK_(\d+)\u0000/g, (_, idx) => codeBlocks[Number(idx)] || "");
    return html;
  }

  // --- UI Updaters ---------------------------------------------------------
  function updateContextUI(ctx) {
    if (!ctx) return;
    state.context = ctx;
    const used = ctx.used || 0;
    const budget = ctx.budget || 3584;
    const numCtx = ctx.num_ctx || 4096;
    $("context-text").textContent = `${used} / ${numCtx}`;
    $("modal-ctx-stats").textContent = `${used} / ${budget} tokens`;
    const pct = Math.min(100, Math.round((used / Math.max(1, budget)) * 100));
    $("ctx-progress-bar").style.width = `${pct}%`;
    $("exchanges-count").textContent = `${ctx.exchanges || 0} exchange(s) in active window`;
    $("summary-box").textContent =
      ctx.summary || "No summary yet \u2014 older messages haven\u2019t been compacted.";
  }

  function presetNameForTemp(temp) {
    if (Math.abs(temp - 0.2) < 0.05) return "precise";
    if (Math.abs(temp - 0.7) < 0.05) return "balanced";
    if (Math.abs(temp - 1.2) < 0.05) return "creative";
    return null;
  }

  function memoryNameForCtx(numCtx) {
    if (numCtx <= 2048) return "short";
    if (numCtx <= 4096) return "medium";
    return "long";
  }

  function updateSettingsUI(settings) {
    if (!settings) return;
    state.settings = settings;
    const temp = Number(settings.temperature ?? 0.7);
    const numCtx = Number(settings.num_ctx ?? 4096);
    $("temp-slider").value = String(temp);
    $("temp-value").textContent = temp.toFixed(1);

    const preset = presetNameForTemp(temp);
    $("preset-indicator").textContent = preset
      ? `${preset[0].toUpperCase() + preset.slice(1)} (${temp.toFixed(1)})`
      : `Temp ${temp.toFixed(1)}`;

    document.querySelectorAll("#preset-buttons button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.preset === preset);
    });
    const memLevel = memoryNameForCtx(numCtx);
    document.querySelectorAll("#memory-buttons button").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.memory === memLevel);
    });
  }

  function renderToolsList(tools) {
    state.tools = tools || [];
    const ul = $("tools-list");
    ul.innerHTML = "";
    if (!state.tools.length) {
      ul.innerHTML = "<li>No MCP tools connected.</li>";
      return;
    }
    for (const t of state.tools) {
      const li = document.createElement("li");
      const strong = document.createElement("strong");
      strong.textContent = t.name;
      li.appendChild(strong);
      if (t.description) {
        li.appendChild(document.createTextNode(` \u2014 ${t.description}`));
      }
      ul.appendChild(li);
    }
  }

  // --- Messages Rendering --------------------------------------------------
  function scrollToBottom() {
    const el = $("chat-scroll");
    el.scrollTop = el.scrollHeight;
  }

  function setEmptyVisible(visible) {
    $("empty-state").classList.toggle("hidden", !visible);
  }

  function createToolPill(tc) {
    const pill = document.createElement("div");
    pill.className = "tool-pill";

    const head = document.createElement("button");
    head.type = "button";
    head.className = "tool-pill-head";

    const title = document.createElement("span");
    title.className = "tool-pill-title";
    const statusIcon = tc.pending ? "\u23F3" : "\u2713";
    title.textContent = `${statusIcon} ${tc.name}`;

    const argPreview = document.createElement("span");
    argPreview.className = "tool-pill-arg";
    argPreview.textContent = tc.arguments ? JSON.stringify(tc.arguments) : "";

    head.appendChild(title);
    head.appendChild(argPreview);

    const detail = document.createElement("div");
    detail.className = "tool-pill-detail hidden";
    const lines = [`Arguments: ${JSON.stringify(tc.arguments || {}, null, 2)}`];
    if (tc.result !== undefined) {
      lines.push(`Result:\n${tc.result}`);
    }
    detail.textContent = lines.join("\n\n");

    head.addEventListener("click", () => {
      detail.classList.toggle("hidden");
    });

    pill.appendChild(head);
    pill.appendChild(detail);
    pill._setResult = (result) => {
      title.textContent = `\u2713 ${tc.name}`;
      detail.textContent = `Arguments: ${JSON.stringify(tc.arguments || {}, null, 2)}\n\nResult:\n${result}`;
    };
    return pill;
  }

  function appendUserMessage(text) {
    setEmptyVisible(false);
    const row = document.createElement("div");
    row.className = "msg-row user";
    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.textContent = text;
    row.appendChild(bubble);
    $("messages").appendChild(row);
    scrollToBottom();
    return row;
  }

  function createAssistantBubble(initialText = "", toolCalls = []) {
    setEmptyVisible(false);
    const row = document.createElement("div");
    row.className = "msg-row assistant";

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    const meta = document.createElement("div");
    meta.className = "msg-meta";
    meta.textContent = state.model ? `Gemma (${state.model})` : "Gemma";
    bubble.appendChild(meta);

    const eventsWrap = document.createElement("div");
    eventsWrap.className = "events-wrap";
    if (!toolCalls.length) eventsWrap.classList.add("hidden");
    bubble.appendChild(eventsWrap);

    for (const tc of toolCalls) {
      eventsWrap.appendChild(createToolPill(tc));
    }

    const typing = document.createElement("div");
    typing.className = "typing-indicator hidden";
    typing.innerHTML =
      '<span class="dot-pulse"></span><span class="dot-pulse"></span><span class="dot-pulse"></span><span>Thinking...</span>';
    bubble.appendChild(typing);

    const body = document.createElement("div");
    body.className = "md-body";
    if (initialText) {
      body.innerHTML = renderMarkdown(initialText);
    }
    bubble.appendChild(body);

    const footer = document.createElement("div");
    footer.className = "msg-footer hidden";
    bubble.appendChild(footer);

    row.appendChild(bubble);
    $("messages").appendChild(row);
    scrollToBottom();

    return {
      row,
      eventsWrap,
      typing,
      body,
      footer,
      rawText: initialText,
      pendingPills: [],
      setThinking(label) {
        typing.classList.remove("hidden");
        typing.lastElementChild.textContent = label || "Thinking...";
        scrollToBottom();
      },
      hideThinking() {
        typing.classList.add("hidden");
      },
      addToolCall(name, args) {
        eventsWrap.classList.remove("hidden");
        const pill = createToolPill({ name, arguments: args, pending: true });
        eventsWrap.appendChild(pill);
        this.pendingPills.push(pill);
        this.setThinking(`Running ${name}...`);
      },
      resolveToolResult(name, result) {
        const pill = this.pendingPills.shift();
        if (pill) pill._setResult(result);
        this.setThinking("Writing reply...");
      },
      addNotice(text, isError = false) {
        eventsWrap.classList.remove("hidden");
        const pill = document.createElement("div");
        pill.className = `notice-pill${isError ? " error" : ""}`;
        pill.textContent = text;
        eventsWrap.appendChild(pill);
        scrollToBottom();
      },
      appendToken(piece) {
        this.hideThinking();
        this.rawText += piece;
        body.innerHTML = renderMarkdown(this.rawText);
        scrollToBottom();
      },
      finalize(finalText, stats) {
        this.hideThinking();
        if (finalText && !this.rawText.trim()) {
          this.rawText = finalText;
          body.innerHTML = renderMarkdown(finalText);
        }
        const replyText = finalText || this.rawText;
        if (replyText) {
          const speakButton = document.createElement("button");
          speakButton.type = "button";
          speakButton.className = "small-btn";
          speakButton.textContent = "Speak";
          speakButton.addEventListener("click", () => speakText(replyText));
          footer.appendChild(speakButton);
          footer.classList.remove("hidden");
        }
        if (stats && stats.eval_count && stats.eval_duration) {
          const tps = (stats.eval_count / (stats.eval_duration / 1e9)).toFixed(1);
          const statsLabel = document.createElement("span");
          statsLabel.textContent = `${tps} tok/s`;
          footer.prepend(statsLabel);
          footer.classList.remove("hidden");
        }
        scrollToBottom();
      },
    };
  }

  // Copy button inside rendered code blocks
  $("messages").addEventListener("click", async (e) => {
    const btn = e.target.closest(".copy-code-btn");
    if (!btn) return;
    const code = btn.nextElementSibling?.textContent || "";
    try {
      await navigator.clipboard.writeText(code);
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = "Copy"; }, 1400);
    } catch {
      btn.textContent = "Failed";
    }
  });

  // --- Notes Sidebar -------------------------------------------------------
  async function loadNotes(query = "") {
    const list = $("notes-list");
    try {
      const url = query.trim() ? `/notes?q=${encodeURIComponent(query.trim())}` : "/notes";
      const res = await apiFetch(url);
      if (!res.ok) throw new Error("Could not load notes");
      const data = await res.json();
      const notes = data.notes || [];
      notes.sort((a, b) => b.id - a.id);
      if (!query.trim()) {
        $("notes-count").textContent = String(notes.length);
        $("notes-count-mobile").textContent = String(notes.length);
      }
      list.innerHTML = "";
      if (!notes.length) {
        const empty = document.createElement("div");
        empty.className = "notes-empty";
        empty.textContent = query.trim()
          ? `No notes match "${query.trim()}".`
          : 'No notes saved yet. Tell Gemma "remember that..." or click + Add.';
        list.appendChild(empty);
        return;
      }
      for (const note of notes) {
        const card = document.createElement("article");
        card.className = "note-card";

        const head = document.createElement("div");
        head.className = "note-card-head";
        const idSpan = document.createElement("span");
        idSpan.className = "note-id";
        idSpan.textContent = `#${note.id}`;
        const dateSpan = document.createElement("span");
        dateSpan.textContent = note.created_at;
        head.appendChild(idSpan);
        head.appendChild(dateSpan);

        const body = document.createElement("div");
        body.className = "note-text";
        body.textContent = note.text;

        card.appendChild(head);
        card.appendChild(body);

        if (note.tags) {
          const tagsWrap = document.createElement("div");
          tagsWrap.className = "note-tags";
          for (const rawTag of note.tags.split(",")) {
            const t = rawTag.trim();
            if (!t) continue;
            const span = document.createElement("span");
            span.className = "note-tag";
            span.textContent = t;
            tagsWrap.appendChild(span);
          }
          if (tagsWrap.children.length) card.appendChild(tagsWrap);
        }
        list.appendChild(card);
      }
    } catch (err) {
      if (err.message !== "Authentication required") {
        list.innerHTML = '<div class="notes-empty">Could not load notes.</div>';
      }
    }
  }

  // --- Initial State & Ollama Check ----------------------------------------
  async function loadInitialState() {
    try {
      const res = await apiFetch("/state");
      if (!res.ok) return;
      const data = await res.json();
      state.model = data.model || "";
      $("model-label").textContent = state.model || "Local assistant";
      $("empty-model-name").textContent = state.model || "Gemma";
      updateSettingsUI(data.settings);
      updateContextUI(data.context);
      renderToolsList(data.tools);

      $("messages").innerHTML = "";
      const msgs = data.messages || [];
      if (msgs.length) {
        setEmptyVisible(false);
        for (const m of msgs) {
          if (m.role === "user") {
            appendUserMessage(m.text);
          } else {
            createAssistantBubble(m.text, m.tool_calls || []);
          }
        }
      } else {
        setEmptyVisible(true);
      }
      await loadNotes($("notes-search").value);
      checkOllamaStatus();
    } catch {
      // Auth modal handles 401
    }
  }

  async function checkOllamaStatus() {
    const dot = $("status-dot");
    const banner = $("ollama-banner");
    dot.className = "status-dot checking";
    try {
      const res = await apiFetch("/ollama-status");
      if (!res.ok) return;
      const data = await res.json();
      if (!data.reachable) {
        dot.className = "status-dot offline";
        dot.title = "Ollama is not reachable";
        $("ollama-banner-title").textContent = "Ollama is offline";
        $("ollama-banner-msg").innerHTML =
          `Start the Ollama app or run <code>ollama serve</code>, then click Recheck.`;
        banner.classList.remove("hidden");
      } else if (!data.model_installed) {
        dot.className = "status-dot offline";
        dot.title = `Model ${data.model} not installed`;
        $("ollama-banner-title").textContent = `Model "${data.model}" not found`;
        $("ollama-banner-msg").innerHTML =
          `Run <code>ollama pull ${escapeHtml(data.model)}</code> in PowerShell, then click Recheck.`;
        banner.classList.remove("hidden");
      } else {
        dot.className = "status-dot online";
        dot.title = `Ollama connected (${data.model})`;
        banner.classList.add("hidden");
      }
    } catch {
      dot.className = "status-dot offline";
    }
  }

  // --- Streaming Chat ------------------------------------------------------
  function setStreaming(active) {
    state.streaming = active;
    $("send-btn").classList.toggle("hidden", active);
    $("stop-btn").classList.toggle("hidden", !active);
    $("chat-input").disabled = active;
  }

  async function sendMessage(text) {
    const trimmed = text.trim();
    if (!trimmed || state.streaming) return;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    state.speechBuffer = "";
    state.streamedSpeech = false;

    appendUserMessage(trimmed);
    const assistantUI = createAssistantBubble();
    assistantUI.setThinking("Thinking...");

    const controller = new AbortController();
    state.abortController = controller;
    setStreaming(true);

    let usedTools = false;
    try {
      const res = await fetch("/chat/stream", {
        method: "POST",
        headers: authHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify({ message: trimmed }),
        signal: controller.signal,
      });

      if (res.status === 401) {
        showAuthModal();
        assistantUI.addNotice("Authentication required.", true);
        assistantUI.hideThinking();
        return;
      }
      if (!res.ok || !res.body) {
        const detail = await res.text();
        throw new Error(detail || `HTTP ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let eventName = "message";
          let dataStr = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) {
              eventName = line.slice(6).trim();
            } else if (line.startsWith("data:")) {
              dataStr += line.slice(5).trim();
            }
          }
          if (!dataStr) continue;
          const payload = JSON.parse(dataStr);

          if (eventName === "token") {
            assistantUI.appendToken(payload.text || "");
            speakChunk(payload.text || "");
          } else if (eventName === "tool_call") {
            usedTools = true;
            assistantUI.addToolCall(payload.name, payload.arguments);
          } else if (eventName === "tool_result") {
            assistantUI.resolveToolResult(payload.name, payload.result);
          } else if (eventName === "tool_error") {
            assistantUI.addNotice(`Retrying tool call (${payload.error})`, false);
          } else if (eventName === "compact") {
            const parts = [];
            if (payload.stubbed) parts.push(`shortened ${payload.stubbed} old tool output(s)`);
            if (payload.dropped) {
              parts.push(`${payload.summarised ? "summarised" : "dropped"} ${payload.dropped} old exchange(s)`);
            }
            assistantUI.addNotice(`Memory compacted: ${parts.join(", ") || "trimmed"}`);
          } else if (eventName === "truncated") {
            assistantUI.addNotice("Your message was trimmed to fit the memory window.");
          } else if (eventName === "error") {
            assistantUI.hideThinking();
            assistantUI.addNotice(payload.message || "Model error", true);
          } else if (eventName === "done") {
            assistantUI.finalize(payload.reply, payload.stats);
            if (state.voiceEnabled) {
              flushSpeech();
              if (!state.streamedSpeech && payload.reply) speakText(payload.reply);
            }
            updateContextUI(payload.context);
          }
        }
      }
    } catch (err) {
      assistantUI.hideThinking();
      if (err.name === "AbortError") {
        assistantUI.addNotice("Generation stopped.");
      } else {
        assistantUI.addNotice(err.message || "Request failed", true);
      }
    } finally {
      state.abortController = null;
      setStreaming(false);
      $("chat-input").focus();
      if (usedTools) {
        loadNotes($("notes-search").value);
      }
    }
  }

  // --- Event Listeners -----------------------------------------------------
  const chatInput = $("chat-input");
  chatInput.addEventListener("input", () => {
    chatInput.style.height = "auto";
    chatInput.style.height = `${Math.min(chatInput.scrollHeight, 160)}px`;
  });

  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      $("chat-form").requestSubmit();
    }
  });

  $("chat-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = chatInput.value;
    if (!text.trim() || state.streaming) return;
    if (state.listening && state.recognition) {
      state.recognition.stop();
    }
    chatInput.value = "";
    chatInput.style.height = "auto";
    sendMessage(text);
  });

  $("stop-btn").addEventListener("click", () => {
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    state.speechBuffer = "";
    if (state.abortController) {
      state.abortController.abort();
    }
  });

  $("voice-btn").addEventListener("click", () => {
    state.voiceEnabled = !state.voiceEnabled;
    localStorage.setItem("gemma_voice_enabled", state.voiceEnabled ? "true" : "false");
    updateVoiceButton();
    if (!state.voiceEnabled && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  });

  $("mic-btn").addEventListener("click", () => {
    if (!state.recognition) return;
    if (state.listening) {
      state.recognitionManualStop = true;
      state.recognition.stop();
    } else {
      try {
        state.recognitionManualStop = false;
        state.recognition.start();
      } catch (_) {
        setListening(false);
      }
    }
  });

  document.querySelectorAll(".starter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.dataset.prompt || "";
      if (prompt) sendMessage(prompt);
    });
  });

  $("clear-memory-btn").addEventListener("click", async () => {
    if (!window.confirm("Clear the conversation and rolling summary? Saved notes will remain unchanged.")) return;
    const res = await apiFetch("/reset", { method: "POST" });
    if (!res.ok) return;
    if ("speechSynthesis" in window) window.speechSynthesis.cancel();
    $("messages").innerHTML = "";
    setEmptyVisible(true);
    $("settings-modal").classList.add("hidden");
    await loadInitialState();
  });

  $("reset-btn").addEventListener("click", async () => {
    if (state.streaming) return;
    if ($("messages").children.length > 0) {
      const ok = window.confirm("Clear this conversation? Your saved notes will remain safe.");
      if (!ok) return;
    }
    const res = await apiFetch("/reset", { method: "POST" });
    if (res.ok) {
      if ("speechSynthesis" in window) window.speechSynthesis.cancel();
      $("messages").innerHTML = "";
      setEmptyVisible(true);
      loadInitialState();
    }
  });

  $("theme-btn").addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    applyTheme(cur === "dark" ? "light" : "dark");
  });

  // Notes actions
  $("notes-search").addEventListener("input", (e) => {
    clearTimeout(state.searchTimer);
    state.searchTimer = setTimeout(() => loadNotes(e.target.value), 220);
  });

  $("refresh-notes-btn").addEventListener("click", () => loadNotes($("notes-search").value));

  $("toggle-add-note-btn").addEventListener("click", () => {
    const form = $("add-note-form");
    form.classList.toggle("hidden");
    if (!form.classList.contains("hidden")) {
      $("new-note-text").focus();
    }
  });

  $("add-note-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errEl = $("add-note-error");
    errEl.classList.add("hidden");
    const text = $("new-note-text").value.trim();
    const tags = $("new-note-tags").value.trim();
    if (!text) return;
    try {
      const res = await apiFetch("/notes", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, tags }),
      });
      if (!res.ok) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || "Could not save note");
      }
      $("new-note-text").value = "";
      $("new-note-tags").value = "";
      $("add-note-form").classList.add("hidden");
      loadNotes($("notes-search").value);
    } catch (err) {
      errEl.textContent = err.message;
      errEl.classList.remove("hidden");
    }
  });

  // Mobile notes drawer
  $("notes-toggle-btn").addEventListener("click", () => {
    $("notes-sidebar").classList.toggle("open");
  });
  $("close-notes-btn").addEventListener("click", () => {
    $("notes-sidebar").classList.remove("open");
  });

  // Settings modal
  const openSettings = () => $("settings-modal").classList.remove("hidden");
  const closeSettings = () => $("settings-modal").classList.add("hidden");
  $("settings-btn").addEventListener("click", openSettings);
  $("context-pill").addEventListener("click", openSettings);
  $("close-settings-btn").addEventListener("click", closeSettings);
  $("settings-modal").addEventListener("click", (e) => {
    if (e.target === $("settings-modal")) closeSettings();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeSettings();
      $("notes-sidebar").classList.remove("open");
    }
  });

  async function postSettings(body) {
    const res = await apiFetch("/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (res.ok) {
      const s = await res.json();
      updateSettingsUI(s);
      // refresh context snapshot in case num_ctx changed
      const st = await apiFetch("/state");
      if (st.ok) {
        const d = await st.json();
        updateContextUI(d.context);
      }
    }
  }

  document.querySelectorAll("#preset-buttons button").forEach((btn) => {
    btn.addEventListener("click", () => postSettings({ preset: btn.dataset.preset }));
  });

  document.querySelectorAll("#memory-buttons button").forEach((btn) => {
    btn.addEventListener("click", () => postSettings({ memory: btn.dataset.memory }));
  });

  $("temp-slider").addEventListener("input", (e) => {
    $("temp-value").textContent = Number(e.target.value).toFixed(1);
  });
  $("temp-slider").addEventListener("change", (e) => {
    postSettings({ temperature: Number(e.target.value) });
  });

  $("ollama-recheck-btn").addEventListener("click", checkOllamaStatus);

  // Auth modal
  $("auth-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    $("auth-error").classList.add("hidden");
    state.token = $("auth-token-input").value.trim();
    sessionStorage.setItem("assistant_token", state.token);
    const res = await fetch("/settings", { headers: authHeaders() });
    if (res.status === 401) {
      $("auth-error").classList.remove("hidden");
      return;
    }
    $("auth-modal").classList.add("hidden");
    loadInitialState();
  });

  // Boot
  initTheme();
  initVoice();
  loadInitialState();
})();
