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

async function loadDocuments() {
  const res = await fetch("/api/documents", { headers: apiHeaders() });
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
    sub.textContent = `${doc.is_default ? "Bawaan" : "Unggahan"} • ${doc.chunk_count} chunk`;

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
  showUploadStatus("Mengunggah dan memproses dokumen...");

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
    summary.textContent = `Lihat Sumber & Skor Kemiripan (${extra.sources.length})`;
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
      const pct = Math.round(src.score * 100);
      header.innerHTML = `<span></span><span class="source-score">Skor: ${src.score.toFixed(2)} (${pct}%)</span>`;
      header.firstChild.textContent = `${src.filename} (Chunk #${src.chunk_index + 1})`;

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

  appendMessage("user", trimmed);
  questionInputEl.value = "";
  sendBtnEl.disabled = true;
  const loadingMsg = appendMessage("assistant", "Sedang mencari informasi di dokumen...");

  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: apiHeaders({ "Content-Type": "application/json" }),
      body: JSON.stringify({ question: trimmed }),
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
