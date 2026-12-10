# Chatbot Transformer RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Membangun aplikasi chatbot RAG berbasis Transformer lokal (`sentence-transformers`) dan API LLM (Gemini/Groq) yang berjalan di browser melalui satu server FastAPI, mendukung dokumen bawaan dan upload multi-format per sesi (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`), percakapan multi-turn, serta panel transparansi sumber & skor kemiripan.

**Architecture:** Satu server Python FastAPI (`app/main.py`) melayani API REST sekaligus antarmuka web statis (`static/`). Dokumen diekstrak dan di-chunk (`app/parsers.py`), di-embed dengan model multilingual lokal (`app/rag.py`) dengan isolasi per `session_id`, lalu dirangkai menjadi jawaban multi-turn oleh API LLM eksternal (`app/llm.py`).

**Tech Stack:** Python 3.14, FastAPI, Uvicorn, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `numpy`, `pypdf`, `python-docx`, `httpx`, `pytest`, Vanilla HTML/CSS/JS.

**Spec:** [2026-12-10-rag-chatbot-design.md](file:///d:/DEVELOPMENT/ANTIGRAVITY/UAS_DATA_MINING_2026/docs/superpowers/specs/2026-12-10-rag-chatbot-design.md)

## Global Constraints
- Single-server web: FastAPI melayani API dan file statis `HTML/CSS/JS` tanpa framework frontend terpisah.
- Format didukung: `.pdf`, `.md`, `.csv`, `.docx`, `.txt`; maksimal `10 MB` per file.
- Transformer lokal: `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi) dengan L2-normalized *cosine similarity* (`numpy`).
- Ambang batas kemiripan minimum (`0.25`) dan `top_k = 4` agar tidak berhalusinasi jika konteks tidak ditemukan.
- Multi-turn: simpan `4-6` giliran terakhir per `session_id` dengan *query rewriting* sebelum *retrieval*.
- Isolasi sesi: dokumen unggahan terpisah per `session_id`; dokumen bawaan (`data/default_docs/`) dibaca bersama dan tidak bisa dihapus pengunjung.

## Review Focus
1. **PDF hasil scan tanpa teks atau file korup:** `parse_document()` harus melempar `DocumentParseError` dengan pesan jelas dalam bahasa Indonesia, dan endpoint upload mengembalikan HTTP `400` tanpa merusak dokumen lain di sesi.
2. **File melebihi batas 10 MB atau ekstensi tidak didukung:** Ditolak sebelum parsing/embedding dengan HTTP `400` dan pesan yang ramah pengguna.
3. **Pertanyaan di luar konteks dokumen (skor < `0.25`):** `POST /api/chat` tidak memaksa LLM menjawab dari luar dokumen; langsung mengembalikan pesan jujur bahwa informasi tidak ditemukan di dokumen yang tersedia, dengan `sources: []`.
4. **API key LLM belum diisi atau gagal dihubungi:** `/api/chat` mengembalikan pesan error yang jelas (HTTP `503` atau pesan terstruktur) tanpa membuat server crash, sementara `/api/documents` dan `/api/health` tetap berjalan normal.
5. **Isolasi antar sesi & perlindungan dokumen bawaan:** Pengunjung A tidak pernah melihat dokumen unggahan Pengunjung B, dan `DELETE /api/documents/{doc_id}` untuk dokumen bawaan ditolak dengan HTTP `403`.

---

### Task 1: Project Setup, Configuration & Environment

**Files:**
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `.gitignore`
- Create: `app/__init__.py`
- Create: `app/config.py`
- Create: `data/default_docs/panduan_data_mining_rag.md`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `Settings` dataclass/model in `app/config.py` with fields: `llm_provider: str`, `llm_api_key: str`, `llm_model: str`, `embedding_model: str`, `max_upload_mb: int`, `similarity_threshold: float`, `top_k: int`, `max_history_turns: int`, `session_ttl_seconds: int`, `default_docs_dir: Path`
  - `get_settings() -> Settings`

- [ ] **Step 1: Create `requirements.txt`, `.env.example`, `.gitignore`, and `app/__init__.py`**
  Include `fastapi`, `uvicorn[standard]`, `python-multipart`, `python-dotenv`, `pypdf`, `python-docx`, `sentence-transformers`, `numpy`, `httpx`, `pytest`.
- [ ] **Step 2: Write the failing test in `tests/test_config.py`**

```python
from app.config import get_settings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = get_settings()
    assert settings.llm_provider == "gemini"
    assert settings.embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert settings.max_upload_mb == 10
    assert settings.similarity_threshold == 0.25
    assert settings.top_k == 4
    assert settings.max_history_turns == 6
```

- [ ] **Step 3: Run test to verify it fails**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_config.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app'`
- [ ] **Step 4: Implement `Settings` and `get_settings() -> Settings` in `app/config.py`, plus `data/default_docs/panduan_data_mining_rag.md`**
  Load `.env` via `python-dotenv` and read values with safe defaults matching Global Constraints. Add a concise Indonesian sample markdown document in `data/default_docs/panduan_data_mining_rag.md` explaining Data Mining, Transformer embeddings, Cosine Similarity, and RAG.
- [ ] **Step 5: Run test to verify it passes**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_config.py -v`
  Expected: PASS

---

### Task 2: Document Parsers & Text Chunker

**Files:**
- Create: `app/parsers.py`
- Test: `tests/test_parsers.py`

**Interfaces:**
- Produces:
  - `DocumentParseError(Exception)`
  - `SUPPORTED_EXTENSIONS = {".pdf", ".md", ".csv", ".docx", ".txt"}`
  - `parse_document(filename: str, content: bytes) -> str`
  - `chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]`

- [ ] **Step 1: Write failing tests in `tests/test_parsers.py`**

```python
import io
import pytest
from docx import Document
from app.parsers import DocumentParseError, chunk_text, parse_document


def test_parse_markdown_and_txt():
    assert "Halo dunia" in parse_document("notes.md", b"# Judul\n\nHalo   dunia")
    assert "Isi teks" in parse_document("info.txt", b"Isi teks")


def test_parse_csv_formats_rows_as_key_value():
    csv_bytes = "nama,nilai\nBudi,90\nSiti,95\n".encode("utf-8")
    text = parse_document("data.csv", csv_bytes)
    assert "nama: Budi" in text
    assert "nilai: 90" in text


def test_parse_docx_extracts_paragraphs():
    doc = Document()
    doc.add_paragraph("Dokumen uji Word.")
    buf = io.BytesIO()
    doc.save(buf)
    text = parse_document("test.docx", buf.getvalue())
    assert "Dokumen uji Word." in text


def test_unsupported_extension_raises():
    with pytest.raises(DocumentParseError):
        parse_document("malware.exe", b"123")


def test_empty_or_corrupt_pdf_raises():
    with pytest.raises(DocumentParseError):
        parse_document("scan.pdf", b"%PDF-1.4 corrupt")


def test_chunk_text_splits_with_overlap():
    text = " ".join(f"kata{i}" for i in range(150))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) >= 3
    assert all(len(c) <= 220 for c in chunks)
```

- [ ] **Step 2: Run tests to verify they fail**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_parsers.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app.parsers'`
- [ ] **Step 3: Implement `DocumentParseError`, `parse_document`, and `chunk_text` in `app/parsers.py`**
  - `.pdf`: `pypdf.PdfReader(io.BytesIO(content))`; raise `DocumentParseError` if reading fails or extracted text is empty (e.g. scanned PDF).
  - `.docx`: `docx.Document(io.BytesIO(content))` extracting paragraphs and table cells.
  - `.csv`: `csv.DictReader` (fallback `csv.reader`) converting each row into `kolom: nilai` lines.
  - `.md` / `.txt`: decode UTF-8 (with `errors="replace"` fallback), normalize whitespace.
  - `chunk_text`: sliding window respecting word boundaries with `overlap < chunk_size`.
- [ ] **Step 4: Run tests to verify they pass**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_parsers.py -v`
  Expected: PASS

---

### Task 3: Transformer Embedding Engine, Session Store & Cosine Similarity Retrieval

**Files:**
- Create: `app/rag.py`
- Test: `tests/test_rag.py`

**Interfaces:**
- Consumes: `parse_document`, `chunk_text` from `app/parsers.py`
- Produces:
  - `ChunkRecord` dataclass (`doc_id: str`, `filename: str`, `chunk_index: int`, `text: str`, `is_default: bool`)
  - `RetrievedChunk` dataclass (`filename: str`, `chunk_index: int`, `text: str`, `score: float`, `is_default: bool`)
  - `DocumentInfo` dataclass (`doc_id: str`, `filename: str`, `chunk_count: int`, `is_default: bool`)
  - `Embedder` protocol (`encode(texts: list[str]) -> np.ndarray`) and `SentenceTransformerEmbedder(model_name: str)`
  - `RAGStore(embedder: Embedder, similarity_threshold: float = 0.25, top_k: int = 4, max_history_turns: int = 6, session_ttl_seconds: int = 3600)` with methods:
    - `add_document(session_id: str | None, filename: str, content: bytes, is_default: bool = False) -> DocumentInfo`
    - `list_documents(session_id: str) -> list[DocumentInfo]`
    - `delete_document(session_id: str, doc_id: str) -> bool` (raises `PermissionError` if `is_default` is True)
    - `search(session_id: str, query: str) -> list[RetrievedChunk]`
    - `get_history(session_id: str) -> list[dict[str, str]]`
    - `append_history(session_id: str, role: str, content: str) -> None`
    - `reset_history(session_id: str) -> None`

- [ ] **Step 1: Write failing tests in `tests/test_rag.py`**
  Use a deterministic `FakeEmbedder` (keyword-vector or hash-based normalized 2D/4D `numpy` vectors) so tests run fast without downloading model weights.

```python
import numpy as np
import pytest
from app.rag import RAGStore


class FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array([
                1.0 if "kucing" in tl else 0.0,
                1.0 if "anjing" in tl else 0.0,
                1.0 if "mining" in tl else 0.0,
                0.01,
            ], dtype=np.float32)
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_session_isolation_and_default_docs():
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.25, top_k=4)
    default_doc = store.add_document(None, "default.md", b"Data mining adalah proses.", is_default=True)
    doc_a = store.add_document("sess-a", "kucing.txt", b"Kucing suka ikan.")

    assert len(store.list_documents("sess-a")) == 2
    assert len(store.list_documents("sess-b")) == 1

    with pytest.raises(PermissionError):
        store.delete_document("sess-a", default_doc.doc_id)

    assert store.delete_document("sess-a", doc_a.doc_id) is True
    assert len(store.list_documents("sess-a")) == 1


def test_search_respects_similarity_threshold():
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.5, top_k=4)
    store.add_document(None, "kucing.txt", b"Kucing adalah hewan lucu.", is_default=True)

    hits = store.search("sess-a", "ceritakan tentang kucing")
    assert len(hits) == 1
    assert hits[0].filename == "kucing.txt"
    assert hits[0].score >= 0.5

    no_hits = store.search("sess-a", "resep nasi goreng")
    assert no_hits == []


def test_history_keeps_recent_turns_and_resets():
    store = RAGStore(embedder=FakeEmbedder(), max_history_turns=2)
    for i in range(4):
        store.append_history("sess-a", "user", f"q{i}")
        store.append_history("sess-a", "assistant", f"a{i}")
    hist = store.get_history("sess-a")
    assert len(hist) == 4  # 2 turns = 4 messages
    assert hist[0]["content"] == "q2"
    store.reset_history("sess-a")
    assert store.get_history("sess-a") == []
```

- [ ] **Step 2: Run tests to verify they fail**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_rag.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app.rag'`
- [ ] **Step 3: Implement `SentenceTransformerEmbedder` and `RAGStore` in `app/rag.py`**
  Compute L2-normalized embeddings, store per-session documents and chat histories with TTL cleanup on access, and compute cosine similarity via `embeddings @ query_vec`.
- [ ] **Step 4: Run tests to verify they pass**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_rag.py -v`
  Expected: PASS

---

### Task 4: LLM Client (Gemini / Groq) & Multi-Turn Query Rewriting

**Files:**
- Create: `app/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Consumes: `RetrievedChunk` from `app/rag.py`
- Produces:
  - `LLMConfigError(Exception)` and `LLMRequestError(Exception)`
  - `LLMClient(provider: str, api_key: str, model: str, transport: httpx.AsyncBaseTransport | None = None)` with async methods:
    - `rewrite_query(question: str, history: list[dict[str, str]]) -> str` (returns `question` unchanged if `history` is empty)
    - `generate_answer(question: str, chunks: list[RetrievedChunk], history: list[dict[str, str]]) -> str`

- [ ] **Step 1: Write failing tests in `tests/test_llm.py`**
  Use `httpx.MockTransport` so no external network calls occur.

```python
import httpx
import pytest
from app.llm import LLMClient, LLMConfigError
from app.rag import RetrievedChunk


@pytest.mark.anyio
async def test_missing_api_key_raises_config_error():
    client = LLMClient(provider="gemini", api_key="", model="gemini-2.5-flash")
    with pytest.raises(LLMConfigError):
        await client.generate_answer("Apa itu RAG?", [], [])


@pytest.mark.anyio
async def test_rewrite_skips_when_no_history():
    client = LLMClient(provider="gemini", api_key="key", model="gemini-2.5-flash")
    assert await client.rewrite_query("Apa itu RAG?", []) == "Apa itu RAG?"


@pytest.mark.anyio
async def test_groq_generate_answer_parses_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "choices": [{"message": {"content": "RAG adalah teknik retrieval."}}]
        })

    client = LLMClient(
        provider="groq",
        api_key="test-key",
        model="llama-3.3-70b-versatile",
        transport=httpx.MockTransport(handler),
    )
    chunks = [RetrievedChunk("doc.md", 0, "RAG menggabungkan retrieval dan LLM.", 0.9, True)]
    answer = await client.generate_answer("Apa itu RAG?", chunks, [])
    assert "RAG" in answer
```

- [ ] **Step 2: Run tests to verify they fail**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_llm.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app.llm'`
- [ ] **Step 3: Implement `LLMClient` in `app/llm.py`**
  Support `gemini` (`generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`) and `groq` (`api.groq.com/openai/v1/chat/completions`) using `httpx.AsyncClient`. Include strict Indonesian system prompt instructing the model to answer only from provided document chunks.
- [ ] **Step 4: Run tests to verify they pass**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_llm.py -v`
  Expected: PASS

---

### Task 5: FastAPI Backend & API Endpoints

**Files:**
- Create: `app/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `get_settings` (`app/config.py`), `RAGStore` (`app/rag.py`), `LLMClient` (`app/llm.py`), `DocumentParseError` (`app/parsers.py`)
- Produces: FastAPI `app` and `create_app(store: RAGStore | None = None, llm_client: LLMClient | None = None) -> FastAPI` with endpoints:
  - `GET /api/health`
  - `GET /api/documents`
  - `POST /api/documents/upload` (enforces `max_upload_mb` = 10 MB, catches `DocumentParseError` -> HTTP 400)
  - `DELETE /api/documents/{doc_id}` (HTTP 403 for default docs, HTTP 404 if missing)
  - `POST /api/chat` (returns `answer`, `rewritten_query`, and `sources` list with `filename`, `chunk_index`, `score`, `text`; if no chunks meet threshold, returns honest Indonesian fallback without calling LLM)
  - `POST /api/chat/reset`
  - Mounts `static/` at `/`

- [ ] **Step 1: Write failing integration tests in `tests/test_api.py`**
  Use `TestClient(create_app(store=test_store, llm_client=fake_llm))` to test health, upload size/format validation, session isolation, delete protection, out-of-context chat fallback, and multi-turn chat with sources.
- [ ] **Step 2: Run tests to verify they fail**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_api.py -v`
  Expected: FAIL with `ModuleNotFoundError: No module named 'app.main'`
- [ ] **Step 3: Implement `create_app` and `app` in `app/main.py`**
  Load `data/default_docs/` on lifespan startup when `store` is not injected. Require/read `X-Session-ID` header (defaulting to `"default"` if omitted in simple API calls, while frontend always sends a UUID).
- [ ] **Step 4: Run tests to verify they pass**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_api.py -v`
  Expected: PASS

---

### Task 6: Browser Frontend UI (Clean Chat + RAG Transparency Panel)

**Files:**
- Create: `static/index.html`
- Create: `static/styles.css`
- Create: `static/app.js`

**Interfaces:**
- Consumes: `/api/health`, `/api/documents`, `/api/documents/upload`, `/api/documents/{doc_id}`, `/api/chat`, `/api/chat/reset` using `X-Session-ID` from `localStorage`.

- [ ] **Step 1: Build `static/index.html`**
  Two-column responsive layout: left sidebar (default docs + uploaded docs list + drag-and-drop upload for `.pdf,.md,.csv,.docx,.txt` + reset chat button) and main chat panel (empty state with clickable sample questions + chat messages + input form).
- [ ] **Step 2: Build `static/styles.css`**
  Clean, accessible, mobile-friendly styling with clear visual distinction between user messages, bot answers, and the collapsible **"Lihat Sumber & Skor Kemiripan"** citation cards.
- [ ] **Step 3: Build `static/app.js`**
  Generate/persist `session_id` in `localStorage`, load documents on startup, handle multi-file upload with error toast/banner, send chat messages, and render bot answers with expandable source snippets and formatted cosine similarity scores (e.g. `0.84 (84%)`).
- [ ] **Step 4: End-to-end verification in browser & full test suite**
  1. Run full test suite: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest -v` (all tests pass).
  2. Start server (`uvicorn app.main:app --port 8000`) and verify `/api/health` and `/` load cleanly in the browser.
