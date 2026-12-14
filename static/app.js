const SESSION_KEY = "rag_chatbot_session_id";

function getSessionId() {
  let sid = localStorage.getItem(SESSION_KEY);
  if (!sid) {
    sid = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}-${Math.random().toString(16).slice(2)}`;
    localStorage.setItem(SESSION_KEY, sid);
  }
  return sid;
}

const sessionId = getSessionId();
const docListEl = document.getElementById("docList");
const docCountEl = document.getElementById("docCount");
const uploadStatusEl = document.getElementById("uploadStatus");
const healthEl = document.getElementById("healthIndicator");
const chatMessagesEl = document.getElementById("chatMessages");
const emptyStateEl = document.getElementById("emptyState");
const chatFormEl = document.getElementById("chatForm");
const questionInputEl = document.getElementById("questionInput");
const sendBtnEl = document.getElementById("sendBtn");
const fileInputEl = document.getElementById("fileInput");
const uploadZoneEl = document.getElementById("uploadZone");
const sidebarEl = document.getElementById("sidebar");
const strategySelectEl = document.getElementById("strategySelect");
const retrievalSelectEl = document.getElementById("retrievalSelect");
const statDocsEl = document.getElementById("statDocs");
const statWordsEl = document.getElementById("statWords");
const statChunksEl = document.getElementById("statChunks");
const statDbEl = document.getElementById("statDb");
const evalPanelEl = document.getElementById("evalPanel");
const evalSummaryBodyEl = document.getElementById("evalSummaryBody");

function apiHeaders(extra = {}) {
  return { "X-Session-ID": sessionId, ...extra };
}

function showUploadStatus(message, isError = false) {
  uploadStatusEl.textContent = message;
  uploadStatusEl.classList.remove("hidden", "error");
  if (isError) uploadStatusEl.classList.add("error");
}

async function loadHealth() {
  try {
    const res = await fetch("/api/health");
    const data = await res.json();
    if (data.llm_configured) {
      healthEl.textContent = `Siap (${data.llm_provider}: ${data.llm_model})`;
      healthEl.className = "health-indicator ok";
    } else {
      healthEl.textContent = "API Key LLM belum diisi di .env";
      healthEl.className = "health-indicator warn";
    }
  } catch {
    healthEl.textContent = "Server tidak merespons";
    healthEl.className = "health-indicator warn";
  }
}

async function loadStats() {
  try {
    const strategy = strategySelectEl.value;
    const res = await fetch(`/api/stats?strategy=${encodeURIComponent(strategy)}`, {
      headers: apiHeaders(),
    });
    if (!res.ok) return;
    const data = await res.json();
    statDocsEl.textContent = String(data.document_count);
    statWordsEl.textContent = Number(data.total_words || 0).toLocaleString("id-ID");
    statChunksEl.textContent = Number(data.chunk_count || 0).toLocaleString("id-ID");
    statDbEl.textContent = "FAISS";
  } catch {
    // Ignore transient stats errors
  }
}

async function loadEvaluation() {
  try {
    const res = await fetch("/api/evaluation");
    if (!res.ok) return;
    const data = await res.json();
    if (!data.available || !data.configs) return;

    evalSummaryBodyEl.innerHTML = "";
    for (const [name, metrics] of Object.entries(data.configs)) {
      const row = document.createElement("div");
      row.className = "eval-row";

      const title = document.createElement("strong");
      title.textContent = name;

      const line = document.createElement("div");
      line.className = "eval-metrics";
      const rAtK = metrics.recall_at_k != null ? `Recall@K: ${(metrics.recall_at_k * 100).toFixed(1)}%` : "Recall@K: -";
      const cp = metrics.context_precision != null ? `CtxPrec: ${(metrics.context_precision * 100).toFixed(1)}%` : "CtxPrec: -";
      const faith = `Faithfulness: ${(metrics.faithfulness * 100).toFixed(1)}%`;
      const rel = `Relevance: ${(metrics.answer_relevance * 100).toFixed(1)}%`;
      const ood = `OOD Acc: ${(metrics.ood_accuracy * 100).toFixed(1)}%`;
      line.textContent = `${rAtK} • ${cp} • ${faith} • ${rel} • ${ood}`;

      row.append(title, line);
      evalSummaryBodyEl.appendChild(row);
    }
    evalPanelEl.classList.remove("hidden");
  } catch {
    // Evaluation optional until evaluate.py runs
  }
}

async function loadDocuments() {
  const strategy = strategySelectEl.value;
  const res = await fetch(`/api/documents?strategy=${encodeURIComponent(strategy)}`, {
    headers: apiHeaders(),
  });
  const docs = await res.json();
  docCountEl.textContent = String(docs.length);
  docListEl.innerHTML = "";

  for (const doc of docs) {
    const li = document.createElement("li");
    li.className = "doc-item";

    const meta = document.createElement("div");
    meta.className = "doc-meta";

    const name = document.createElement("div");
    name.className = "doc-name";
    name.textContent = doc.filename;
    name.title = doc.filename;

    const sub = document.createElement("div");
    sub.className = "doc-sub";
    const words = doc.word_count ? ` • ${Number(doc.word_count).toLocaleString("id-ID")} kata` : "";
    sub.textContent = `${doc.is_default ? "Jurnal Bawaan" : "Unggahan"} • ${doc.chunk_count} chunk${words}`;

    meta.append(name, sub);
    li.appendChild(meta);

    if (!doc.is_default) {
      const delBtn = document.createElement("button");
      delBtn.className = "btn-delete";
      delBtn.type = "button";
      delBtn.textContent = "✕";
      delBtn.title = "Hapus dokumen";
      delBtn.addEventListener("click", () => deleteDocument(doc.doc_id));
      li.appendChild(delBtn);
    }

    docListEl.appendChild(li);
  }
  await loadStats();
}

async function deleteDocument(docId) {
  const res = await fetch(`/api/documents/${docId}`, {
    method: "DELETE",
    headers: apiHeaders(),
  });
  if (res.ok) {
    await loadDocuments();
  }
}

async function uploadFiles(files) {
  if (!files || files.length === 0) return;
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  showUploadStatus("Mengunggah, preprocessing, dan mengindeks ke FAISS...");

  try {
    const res = await fetch("/api/documents/upload", {
      method: "POST",
      headers: apiHeaders(),
      body: formData,
    });
    const data = await res.json();
    if (!res.ok) {
      showUploadStatus(data.detail || "Gagal mengunggah dokumen.", true);
      return;
    }
    showUploadStatus(`${data.uploaded.length} dokumen berhasil ditambahkan.`);
    await loadDocuments();
  } catch {
    showUploadStatus("Terjadi kesalahan jaringan saat mengunggah.", true);
  } finally {
    fileInputEl.value = "";
  }
}

function appendMessage(role, text, extra = null) {
  emptyStateEl.classList.add("hidden");
  const msg = document.createElement("div");
  msg.className = `message ${role}`;
  msg.textContent = text;

  if (role === "assistant" && extra && extra.sources && extra.sources.length > 0) {
    const details = document.createElement("details");
    details.className = "sources-box";

    const summary = document.createElement("summary");
    summary.textContent = `Lihat Sumber & Skor Kemiripan (${extra.sources.length} • ${extra.chunking_strategy}/${extra.retrieval_mode})`;
    details.appendChild(summary);

    if (extra.rewritten_query && extra.rewritten_query !== extra.original_question) {
      const note = document.createElement("div");
      note.className = "rewritten-note";
      note.textContent = `Kueri pencarian: "${extra.rewritten_query}"`;
      details.appendChild(note);
    }

    for (const src of extra.sources) {
      const card = document.createElement("div");
      card.className = "source-card";

      const header = document.createElement("div");
      header.className = "source-card-header";
      const fileSpan = document.createElement("span");
      fileSpan.textContent = `${src.filename} (Chunk #${src.chunk_index + 1})`;
      const scoreSpan = document.createElement("span");
      scoreSpan.className = "source-score";
      const pct = Math.round(src.score * 100);
      if (extra.retrieval_mode === "hybrid") {
        scoreSpan.textContent = `Hybrid: ${src.score.toFixed(2)} (${pct}%) | Dense: ${src.dense_score.toFixed(2)} | BM25: ${src.bm25_score.toFixed(2)}`;
      } else {
        scoreSpan.textContent = `Cosine: ${src.score.toFixed(2)} (${pct}%)`;
      }
      header.append(fileSpan, scoreSpan);

      const snippet = document.createElement("p");
      snippet.className = "source-snippet";
      snippet.textContent = src.text;

      card.append(header, snippet);
      details.appendChild(card);
    }
    msg.appendChild(details);
  }

  chatMessagesEl.appendChild(msg);
  chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  return msg;
}

async function sendQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed) return;

  const chunkingStrategy = strategySelectEl.value;
  const retrievalMode = retrievalSelectEl.value;

  appendMessage("user", trimmed);
  questionInputEl.value = "";
  sendBtnEl.disabled = true;
  const loadingMsg = appendMessage("assistant", "Sedang mencari di indeks FAISS & menyusun jawaban...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({
        question: trimmed,
        chunking_strategy: chunkingStrategy,
        retrieval_mode: retrievalMode,
      }),
    });
    const data = await res.json();
    loadingMsg.remove();

    if (!res.ok) {
      appendMessage("assistant", `Maaf, terjadi kendala: ${data.detail || "Gagal memproses pertanyaan."}`);
      return;
    }

    appendMessage("assistant", data.answer, {
      sources: data.sources,
      rewritten_query: data.rewritten_query,
      original_question: trimmed,
      chunking_strategy: data.chunking_strategy || chunkingStrategy,
      retrieval_mode: data.retrieval_mode || retrievalMode,
    });
  } catch {
    loadingMsg.remove();
    appendMessage("assistant", "Maaf, tidak dapat terhubung ke server.");
  } finally {
    sendBtnEl.disabled = false;
    questionInputEl.focus();
  }
}

chatFormEl.addEventListener("submit", (e) => {
  e.preventDefault();
  sendQuestion(questionInputEl.value);
});

questionInputEl.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQuestion(questionInputEl.value);
  }
});

strategySelectEl.addEventListener("change", () => loadDocuments());
fileInputEl.addEventListener("change", (e) => uploadFiles(e.target.files));

uploadZoneEl.addEventListener("dragover", (e) => {
  e.preventDefault();
  uploadZoneEl.classList.add("dragover");
});

uploadZoneEl.addEventListener("dragleave", () => {
  uploadZoneEl.classList.remove("dragover");
});

uploadZoneEl.addEventListener("drop", (e) => {
  e.preventDefault();
  uploadZoneEl.classList.remove("dragover");
  uploadFiles(e.dataTransfer.files);
});

document.querySelectorAll(".sample-chip").forEach((btn) => {
  btn.addEventListener("click", () => sendQuestion(btn.textContent));
});

document.getElementById("resetChatBtn").addEventListener("click", async () => {
  await fetch("/api/chat/reset", { method: "POST", headers: apiHeaders() });
  chatMessagesEl.querySelectorAll(".message").forEach((el) => el.remove());
  emptyStateEl.classList.remove("hidden");
});

document.getElementById("toggleSidebarBtn").addEventListener("click", () => {
  sidebarEl.classList.toggle("open");
});

loadHealth();
loadDocuments();
loadEvaluation();
