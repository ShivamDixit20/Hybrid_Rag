const els = {
  statusCard: document.getElementById("status-card"),
  statusText: document.getElementById("status-text"),
  modelBadge: document.getElementById("model-badge"),
  dropzone: document.getElementById("dropzone"),
  fileInput: document.getElementById("file-input"),
  uploadFeedback: document.getElementById("upload-feedback"),
  docList: document.getElementById("doc-list"),
  sourceFilter: document.getElementById("source-filter"),
  refreshDocs: document.getElementById("refresh-docs"),
  messages: document.getElementById("messages"),
  welcome: document.getElementById("welcome"),
  queryForm: document.getElementById("query-form"),
  questionInput: document.getElementById("question-input"),
  sendBtn: document.getElementById("send-btn"),
  clearChat: document.getElementById("clear-chat"),
};

let isBusy = false;

async function fetchStatus() {
  try {
    const res = await fetch("/ready");
    const data = await res.json();
    els.statusCard.classList.remove("loading", "ok", "warn", "err");
    if (data.ready) {
      els.statusCard.classList.add("ok");
      els.statusText.textContent = `Ready · ${data.indexed_documents} docs · ${data.indexed_chunks} chunks`;
    } else if (data.vector_store_ok && !data.groq_key_configured) {
      els.statusCard.classList.add("warn");
      els.statusText.textContent = "Set GROQ_API_KEY in .env to answer";
    } else {
      els.statusCard.classList.add("err");
      els.statusText.textContent = "Vector store unavailable";
    }
    els.modelBadge.textContent =
      `Model: ${data.groq_model} · Embeddings: ${data.embedding_model} · RRF Hybrid`;
  } catch {
    els.statusCard.className = "status-card err";
    els.statusText.textContent = "Server unreachable";
  }
}

async function fetchDocuments() {
  try {
    const res = await fetch("/api/documents");
    const docs = await res.json();
    const prevFilter = els.sourceFilter.value;

    els.sourceFilter.innerHTML = `<option value="">All documents (${docs.length})</option>`;
    els.docList.innerHTML = "";

    if (!docs.length) {
      els.docList.innerHTML = `<li class="empty-docs">No documents indexed yet.</li>`;
      return;
    }

    for (const doc of docs) {
      const opt = document.createElement("option");
      opt.value = doc.source;
      opt.textContent = doc.source;
      els.sourceFilter.appendChild(opt);

      const li = document.createElement("li");
      li.className = "doc-item";

      const info = document.createElement("div");
      info.className = "doc-info";
      const name = document.createElement("span");
      name.className = "doc-name";
      name.title = doc.source;
      name.textContent = doc.source;
      const meta = document.createElement("span");
      meta.className = "doc-meta";
      meta.textContent = `${doc.chunk_count} chunks · ${doc.file_type}`;
      info.append(name, meta);

      const delBtn = document.createElement("button");
      delBtn.className = "icon-btn danger";
      delBtn.title = `Delete ${doc.source}`;
      delBtn.textContent = "✕";
      delBtn.onclick = () => deleteDocument(doc.source);

      li.append(info, delBtn);
      els.docList.appendChild(li);
    }

    if ([...els.sourceFilter.options].some((o) => o.value === prevFilter)) {
      els.sourceFilter.value = prevFilter;
    }
  } catch (err) {
    console.error("Failed to fetch docs", err);
  }
}

async function deleteDocument(source) {
  if (!confirm(`Remove "${source}" and all its indexed chunks?`)) return;
  const res = await fetch(`/api/documents/${encodeURIComponent(source)}`, { method: "DELETE" });
  if (res.ok) {
    await Promise.all([fetchDocuments(), fetchStatus()]);
  }
}

function showFeedback(text, kind = "ok") {
  els.uploadFeedback.textContent = text;
  els.uploadFeedback.className = `feedback ${kind}`;
}

async function uploadFile(file) {
  if (!file) return;
  showFeedback(`Indexing ${file.name}…`, "ok");
  const fd = new FormData();
  fd.append("file", file);
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      showFeedback(data.detail || "Upload failed.", "err");
      return;
    }
    const item = data.results?.[0];
    if (item?.status === "failed") {
      showFeedback(`Failed: ${item.detail}`, "err");
    } else {
      showFeedback(`Indexed ${file.name} (${data.total_chunks_added} chunks).`, "ok");
    }
    await Promise.all([fetchDocuments(), fetchStatus()]);
  } catch (err) {
    showFeedback(`Upload error: ${err.message}`, "err");
  }
}

function addUserMessage(text) {
  if (els.welcome) els.welcome.remove();
  const wrap = document.createElement("div");
  wrap.className = "msg user";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrap.appendChild(bubble);
  els.messages.appendChild(wrap);
  scrollToBottom();
}

function createAssistantMessage() {
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = "Retrieving context…";
  const telemetry = document.createElement("div");
  telemetry.className = "msg-telemetry";
  const citationsContainer = document.createElement("div");
  wrap.append(bubble, telemetry, citationsContainer);
  els.messages.appendChild(wrap);
  scrollToBottom();
  return { bubble, telemetry, citationsContainer };
}

function renderCitations(container, citations) {
  container.innerHTML = "";
  if (!citations?.length) return;
  const details = document.createElement("details");
  details.className = "citations";
  details.open = true;

  const summary = document.createElement("summary");
  summary.textContent = `Sources (${citations.length} retrieved)`;
  details.appendChild(summary);

  const grid = document.createElement("div");
  grid.className = "citation-grid";
  for (const c of citations) {
    const card = document.createElement("div");
    card.className = "citation-card";
    const head = document.createElement("div");
    head.className = "citation-head";
    let loc = `[${c.index}] ${c.source}`;
    if (c.page != null) loc += ` · p.${c.page}`;
    head.textContent = loc;

    const ranks = document.createElement("div");
    ranks.className = "citation-ranks";
    const parts = [`RRF ${c.score.toFixed(4)}`];
    if (c.vector_rank != null) parts.push(`vec #${c.vector_rank}`);
    if (c.bm25_rank != null) parts.push(`bm25 #${c.bm25_rank}`);
    if (c.section) parts.push(`§ ${c.section}`);
    ranks.textContent = parts.join(" · ");

    const snippet = document.createElement("p");
    snippet.className = "citation-snippet";
    snippet.textContent = c.snippet;

    card.append(head, ranks, snippet);
    grid.appendChild(card);
  }
  details.appendChild(grid);
  container.appendChild(details);
}

function scrollToBottom() {
  els.messages.scrollTop = els.messages.scrollHeight;
}

async function submitQuestion(question) {
  const q = question.trim();
  if (!q || isBusy) return;
  isBusy = true;
  els.sendBtn.disabled = true;
  els.questionInput.value = "";
  els.questionInput.style.height = "auto";

  addUserMessage(q);
  const { bubble, telemetry, citationsContainer } = createAssistantMessage();

  const body = { question: q };
  if (els.sourceFilter.value) body.source_filter = els.sourceFilter.value;

  try {
    const res = await fetch("/api/query/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let answerText = "";
    let started = false;

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        const eventLine = frame.split("\n").find((l) => l.startsWith("event:"));
        const dataLine = frame.split("\n").find((l) => l.startsWith("data:"));
        if (!eventLine || !dataLine) continue;

        const eventName = eventLine.slice(6).trim();
        const payload = JSON.parse(dataLine.slice(5).trim());

        if (eventName === "citations") {
          renderCitations(citationsContainer, payload.citations);
          telemetry.textContent = `Retrieval: ${payload.retrieval_ms}ms · Model: ${payload.model}`;
          if (!started) bubble.textContent = "";
        } else if (eventName === "token") {
          started = true;
          answerText += payload.text;
          bubble.textContent = answerText;
          scrollToBottom();
        } else if (eventName === "done") {
          const lat = payload.latency;
          telemetry.textContent =
            `Retrieval: ${lat.retrieval_ms}ms · Generation: ${lat.generation_ms}ms · Total: ${lat.total_ms}ms`;
        } else if (eventName === "error") {
          bubble.classList.add("error");
          bubble.textContent = payload.message;
        }
      }
    }
  } catch (err) {
    bubble.classList.add("error");
    bubble.textContent = `Request failed: ${err.message}`;
  } finally {
    isBusy = false;
    els.sendBtn.disabled = false;
    els.questionInput.focus();
  }
}

// Event listeners
els.queryForm.addEventListener("submit", (e) => {
  e.preventDefault();
  submitQuestion(els.questionInput.value);
});

els.questionInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitQuestion(els.questionInput.value);
  }
});

els.questionInput.addEventListener("input", () => {
  els.questionInput.style.height = "auto";
  els.questionInput.style.height = `${Math.min(els.questionInput.scrollHeight, 140)}px`;
});

els.refreshDocs.addEventListener("click", () => {
  fetchDocuments();
  fetchStatus();
});

els.clearChat.addEventListener("click", () => {
  els.messages.innerHTML = "";
  if (els.welcome) els.messages.appendChild(els.welcome);
});

els.fileInput.addEventListener("change", (e) => {
  uploadFile(e.target.files?.[0]);
  els.fileInput.value = "";
});

for (const evt of ["dragenter", "dragover"]) {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.add("dragover");
  });
}
for (const evt of ["dragleave", "drop"]) {
  els.dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("dragover");
  });
}
els.dropzone.addEventListener("drop", (e) => {
  uploadFile(e.dataTransfer?.files?.[0]);
});

document.querySelectorAll(".suggestion-chip").forEach((btn) => {
  btn.addEventListener("click", () => submitQuestion(btn.textContent));
});

// Boot
fetchStatus();
fetchDocuments();
