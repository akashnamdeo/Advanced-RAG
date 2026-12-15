// Generic chat UI for the RAG API. Same origin as the API by default;
// set window.API_BASE before this script to point at another host.
const API = (window.API_BASE || "") + "/api";
const STORE_KEY = "rag-chat-v1";
const HEALTH_POLL_MS = 60000;

const $ = (id) => document.getElementById(id);
const els = {
  messages: $("messages"), empty: $("empty"), chat: $("chat"), input: $("input"), send: $("send"),
  composer: $("composer"), suggestions: $("suggestions"), docList: $("doc-list"), docCount: $("doc-count"),
  docSearch: $("doc-search"), overall: $("overall-status"), retriever: $("status-retriever"),
  generator: $("status-generator"), sidebar: $("sidebar"), backdrop: $("backdrop"),
};

let state = loadState();
let documents = [];
let busy = false;

// ---------------------------------------------------------------- persistence
function loadState() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORE_KEY));
    if (saved && Array.isArray(saved.messages)) return saved;
  } catch (_) { /* storage unavailable or corrupt */ }
  return { sessionId: null, messages: [] };
}
function saveState() {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (_) { /* ignore */ }
}

// ---------------------------------------------------------------- safe markdown
function escapeHtml(s) {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}
function inline(s) {
  return s
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
}
function renderMarkdown(text) {
  const blocks = escapeHtml(text || "").split(/```/);
  let html = "";
  blocks.forEach((block, i) => {
    if (i % 2 === 1) { html += `<pre><code>${block.replace(/^\w*\n/, "")}</code></pre>`; return; }
    let list = null;
    const close = () => { if (list) { html += `</${list}>`; list = null; } };
    for (const raw of block.split("\n")) {
      const line = raw.trimEnd();
      let m;
      if ((m = line.match(/^\s*[-*•]\s+(.*)/))) {
        if (list !== "ul") { close(); html += "<ul>"; list = "ul"; }
        html += `<li>${inline(m[1])}</li>`;
      } else if ((m = line.match(/^\s*\d+[.)]\s+(.*)/))) {
        if (list !== "ol") { close(); html += "<ol>"; list = "ol"; }
        html += `<li>${inline(m[1])}</li>`;
      } else if ((m = line.match(/^#{1,4}\s+(.*)/))) {
        close(); html += `<h4>${inline(m[1])}</h4>`;
      } else if (line.trim() === "") {
        close();
      } else {
        close(); html += `<p>${inline(line)}</p>`;
      }
    }
    close();
  });
  return html;
}

// ---------------------------------------------------------------- rendering
const BOT_ICON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 8V4H8"/><rect x="4" y="8" width="16" height="12" rx="2"/><path d="M2 14h2M20 14h2M15 13v2M9 13v2"/></svg>';

function renderAll() {
  els.messages.innerHTML = "";
  state.messages.forEach((m) => els.messages.appendChild(messageEl(m)));
  els.empty.style.display = state.messages.length ? "none" : "";
  scrollDown();
}

function messageEl(m) {
  const wrap = document.createElement("div");
  if (m.role === "user") {
    wrap.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = m.content;
    wrap.appendChild(bubble);
    return wrap;
  }
  const blocked = m.guardrail && m.guardrail.status !== "ok";
  wrap.className = "msg bot" + (blocked || m.error ? " blocked" : "");
  let html = "";
  if (m.error) html += `<div class="notice error">Error</div>`;
  else if (blocked) html += `<div class="notice">${m.guardrail.status === "blocked" ? "Blocked by guardrail" : "Answer withheld"}</div>`;
  html += `<div class="content">${renderMarkdown(m.content)}</div>`;
  if (m.sources && m.sources.length) {
    html += `<details class="sources"><summary>${m.sources.length} source${m.sources.length > 1 ? "s" : ""}</summary><div class="source-list">`;
    for (const s of m.sources) {
      const title = escapeHtml(s.title || s.document);
      const link = /^https?:\/\//.test(s.url || "") ? `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">${title}</a>` : title;
      html += `<div class="source"><div class="source-title">${link}${s.page ? `<span class="source-page">p. ${s.page}</span>` : ""}</div>`
        + (s.snippet ? `<div class="source-snippet">${escapeHtml(s.snippet)}</div>` : "") + `</div>`;
    }
    html += `</div></details>`;
  }
  if (!m.error) {
    html += `<div class="meta-line">${m.latency_ms ? `<span>${(m.latency_ms / 1000).toFixed(1)} s</span>` : ""}`
      + `<button class="copy-btn" type="button">Copy</button></div>`;
  }
  wrap.innerHTML = `<div class="avatar">${BOT_ICON}</div><div class="bubble">${html}</div>`;
  const copy = wrap.querySelector(".copy-btn");
  if (copy) copy.addEventListener("click", () => {
    navigator.clipboard?.writeText(m.content).then(() => { copy.textContent = "Copied"; setTimeout(() => (copy.textContent = "Copy"), 1200); });
  });
  return wrap;
}

function typingEl() {
  const wrap = document.createElement("div");
  wrap.className = "msg bot";
  wrap.id = "typing";
  wrap.innerHTML = `<div class="avatar">${BOT_ICON}</div><div class="bubble"><div class="typing"><span></span><span></span><span></span></div></div>`;
  return wrap;
}

function scrollDown() { els.chat.scrollTop = els.chat.scrollHeight; }

// ---------------------------------------------------------------- chat
async function send(text) {
  text = text.trim();
  if (!text || busy) return;
  busy = true;
  updateSendButton();
  state.messages.push({ role: "user", content: text });
  saveState();
  renderAll();
  els.messages.appendChild(typingEl());
  scrollDown();

  try {
    const res = await fetch(`${API}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: text, session_id: state.sessionId }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `Request failed (${res.status})`);
    state.sessionId = data.session_id;
    state.messages.push({ role: "bot", content: data.answer, sources: data.sources, guardrail: data.guardrail, latency_ms: data.latency_ms });
  } catch (err) {
    state.messages.push({ role: "bot", content: String(err.message || err), error: true });
  } finally {
    busy = false;
    saveState();
    renderAll();
    updateSendButton();
    els.input.focus();
  }
}

function newChat() {
  state = { sessionId: null, messages: [] };
  saveState();
  renderAll();
  closeSidebar();
  els.input.focus();
}

// ---------------------------------------------------------------- knowledge base
function renderDocuments(filter = "") {
  const q = filter.toLowerCase();
  const shown = documents.filter((d) => (d.title + " " + d.document).toLowerCase().includes(q));
  els.docList.innerHTML = shown.length ? "" : '<li class="muted small" style="padding:6px 8px">No documents</li>';
  for (const d of shown) {
    const li = document.createElement("li");
    const meta = `<span class="doc-meta">${escapeHtml(d.document)}${d.pages ? ` · ${d.pages} pages` : ""}</span>`;
    li.innerHTML = /^https?:\/\//.test(d.url || "")
      ? `<a href="${escapeHtml(d.url)}" target="_blank" rel="noopener" title="${escapeHtml(d.title)}">${escapeHtml(d.title)}${meta}</a>`
      : `<span class="doc" title="${escapeHtml(d.title)}">${escapeHtml(d.title)}${meta}</span>`;
    els.docList.appendChild(li);
  }
}

function renderSuggestions() {
  const picks = [...documents].sort(() => Math.random() - 0.5).slice(0, 2);
  const prompts = [
    "What topics do these documents cover?",
    ...picks.map((d) => `Summarise the key findings of "${d.title}"`),
    "Which methods are compared and how do they perform?",
  ].slice(0, 4);
  els.suggestions.innerHTML = "";
  for (const p of prompts) {
    const b = document.createElement("button");
    b.className = "suggestion";
    b.type = "button";
    b.textContent = p;
    b.addEventListener("click", () => send(p));
    els.suggestions.appendChild(b);
  }
}

async function loadInfo() {
  try {
    const [info, docs] = await Promise.all([
      fetch(`${API}/info`).then((r) => r.json()),
      fetch(`${API}/documents`).then((r) => r.json()),
    ]);
    document.title = info.title;
    $("brand-title").textContent = info.title;
    $("topbar-title").textContent = info.title;
    documents = Array.isArray(docs) ? docs : [];
    els.docCount.textContent = documents.length;
    $("empty-sub").textContent = `Answers come only from the ${documents.length} document${documents.length === 1 ? "" : "s"} in the knowledge base, with sources.`;
  } catch (_) {
    els.docList.innerHTML = '<li class="muted small" style="padding:6px 8px">Could not load documents</li>';
  }
  renderDocuments();
  renderSuggestions();
}

// ---------------------------------------------------------------- health
function setStatus(el, ok, meta) {
  el.classList.toggle("ok", ok);
  el.classList.toggle("down", !ok);
  const m = el.querySelector(".meta");
  if (m) m.textContent = meta || "";
}

async function checkHealth() {
  try {
    const res = await fetch(`${API}/health/ready`);
    const data = await res.json();
    const r = data.retriever || {}, g = data.generator || {};
    setStatus(els.retriever, r.status === "ok", r.status === "ok" ? `${r.chunks} chunks` : "down");
    setStatus(els.generator, g.status === "ok", g.status === "ok" ? g.model : "down");
    setStatus(els.overall, data.status === "ok");
    els.overall.querySelector(".label").textContent = data.status === "ok" ? "All systems ready" : "Degraded";
  } catch (_) {
    setStatus(els.retriever, false, "unreachable");
    setStatus(els.generator, false, "unreachable");
    setStatus(els.overall, false);
    els.overall.querySelector(".label").textContent = "API unreachable";
  }
}

async function runCheck(kind) {
  const btn = $(`check-${kind}`);
  const box = $("check-result");
  const url = kind === "retriever" ? `${API}/health/retriever?deep=true` : `${API}/health/generator?fresh=true`;
  const label = kind === "retriever" ? "Retriever" : "Generator";
  btn.disabled = true;
  btn.textContent = "Checking…";
  box.hidden = false;
  box.className = "check-result";
  box.innerHTML = `<div class="title">${label}: checking…</div>`;
  try {
    const res = await fetch(url);
    const data = await res.json();
    const ok = data.status === "ok";
    box.className = "check-result " + (ok ? "ok" : "down");
    const rows = Object.entries(data)
      .filter(([k]) => k !== "status")
      .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(String(v))}</dd>`).join("");
    box.innerHTML = `<div class="title"><span class="dot"></span>${label}: ${ok ? "working" : "down"}</div><dl>${rows}</dl>`;
    const meta = kind === "retriever" ? (ok ? `${data.chunks} chunks` : "down") : (ok ? data.model : "down");
    setStatus(kind === "retriever" ? els.retriever : els.generator, ok, meta);
  } catch (_) {
    box.className = "check-result down";
    box.innerHTML = `<div class="title"><span class="dot"></span>${label}: API unreachable</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = `Check ${kind}`;
  }
}

// ---------------------------------------------------------------- input + layout
function updateSendButton() { els.send.disabled = busy || !els.input.value.trim(); }
function autoGrow() { els.input.style.height = "auto"; els.input.style.height = Math.min(els.input.scrollHeight, 200) + "px"; }
function closeSidebar() { els.sidebar.classList.remove("open"); els.backdrop.classList.remove("open"); }

els.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const text = els.input.value;
  els.input.value = "";
  autoGrow();
  send(text);
});
els.input.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); els.composer.requestSubmit(); }
});
els.input.addEventListener("input", () => { autoGrow(); updateSendButton(); });
els.docSearch.addEventListener("input", (e) => renderDocuments(e.target.value));
$("new-chat").addEventListener("click", newChat);
$("check-retriever").addEventListener("click", () => runCheck("retriever"));
$("check-generator").addEventListener("click", () => runCheck("generator"));
$("menu-btn").addEventListener("click", () => { els.sidebar.classList.add("open"); els.backdrop.classList.add("open"); });
els.backdrop.addEventListener("click", closeSidebar);

renderAll();
loadInfo();
checkHealth();
setInterval(checkHealth, HEALTH_POLL_MS);
els.input.focus();
