# UAS S2 Data Mining RAG Chatbot Upgrade Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Meng-upgrade aplikasi Chatbot Transformer RAG agar memenuhi seluruh spesifikasi teknis dan rubrik penilaian UAS S2 Teknik Informatika UNPAM (100% bobot): preprocessing eksplisit, 2 strategi chunking (Fixed-Size vs Recursive), Vector Database FAISS persisten, Hybrid Search (BM25 + Dense), sitasi inline di prompt, dashboard interaktif, dataset 20 jurnal Keamanan Informasi (78.410 kata), serta modul evaluasi `evaluate.py` dengan 20 Q&A ground truth dan analisis ablasi.

**Architecture:** Mempertahankan arsitektur modular FastAPI + Vanilla HTML/CSS/JS dengan menambahkan lapisan Vector DB FAISS persisten (`data/index/<strategy>/`), mesin skor BM25 murni Python berbasis token hasil preprocessing, serta entrypoint root sesuai luaran soal (`app.py`, `ingest.py`, `rag_pipeline.py`, `evaluate.py`).

**Tech Stack:** Python 3.14, FastAPI, Uvicorn, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `faiss-cpu` (`IndexFlatIP`), `pymupdf`, `python-docx`, `numpy`, `httpx`, `pytest`.

**Spec:** [SOAL UAS MK Data MIning Projek Chatbot-Kelas Rabu,dan Sabtu-smt 2026-2027.pdf](file:///d:/KULIAH%20S2%20UNPAM/DATA%20MINING/UAS/SOAL%20UAS%20MK%20Data%20MIning%20%20Projek%20Chatbot-Kelas%20Rabu,dan%20Sabtu-smt%202026-2027.pdf) & [2026-12-10-rag-chatbot-design.md](file:///d:/DEVELOPMENT/ANTIGRAVITY/UAS_DATA_MINING_2026/docs/superpowers/specs/2026-12-10-rag-chatbot-design.md)

## Global Constraints
- Dataset utama: 20 jurnal PDF Keamanan Informasi di `data/default_docs/` (78.410 kata, memenuhi syarat >= 20 dokumen dan >= 15.000 kata).
- Preprocessing eksplisit: *case folding*, pembersihan tanda baca, dan *tokenizing* terdokumentasi dan terpakai nyata di BM25 serta statistik dashboard.
- Minimal 2 strategi chunking: `fixed` (Fixed-Size Chunking) dan `recursive` (Recursive Chunking berbasis paragraf/kalimat) dapat dipilih di API, UI, dan dibandingkan di `evaluate.py`.
- Vector Database: FAISS (`faiss.IndexFlatIP` dengan vektor L2-normalized) tersimpan persisten di `data/index/{strategy}/` agar startup cepat tanpa re-embed 20 PDF setiap restart.
- Optimasi lanjutan: Hybrid Search (BM25 + Dense FAISS) dengan skor gabungan dan transparansi skor `dense_score` + `bm25_score`, plus *Conversational Memory* multi-turn.
- Sitasi inline wajib pada jawaban RAG (`[nama_file]`) dan penolakan jujur pada pertanyaan *out-of-domain*.
- Evaluasi akademik: 20 pasang Q&A *ground truth* (10 *single-hop*, 5 *multi-hop*, 5 *out-of-domain*), metrik `Recall@K`, `Context Precision`, `Faithfulness`, `Answer Relevance`, dan analisis ablasi (`baseline_no_rag` vs `rag_fixed_dense` vs `rag_recursive_dense` vs `rag_recursive_hybrid`), diekspor ke `.csv` dan `.json`.
- Seluruh 21 test lama tetap lulus tanpa regresi; `.env` tidak pernah bocor di error, log, atau git.

## Review Focus
1. **PDF jurnal multi-kolom / font CFF Type1:** Menggunakan `pymupdf` (fallback `pypdf`) agar ekstraksi teks bersih tanpa banjir warning `fontTools` dan tetap menolak PDF hasil scan tanpa teks dengan `DocumentParseError`.
2. **Sinkronisasi cache FAISS saat isi `data/default_docs/` berubah:** Menyimpan *manifest* nama file + ukuran + mtime di `data/index/{strategy}/manifest.json`; jika isi folder berubah, index dibangun ulang otomatis agar tidak menyajikan data basi.
3. **Skor Hybrid BM25 + Dense tidak memicu false-positive pada pertanyaan *out-of-domain*:** Gate ambang batas *out-of-domain* tetap mengacu pada skor semantik Dense (`dense_score >= similarity_threshold`) atau skor gabungan terkalibrasi, sehingga pertanyaan jebakan tidak lolos hanya karena 1 kata umum cocok di BM25.
4. **Hapus dokumen unggahan sesi pada index FAISS:** Penghapusan dokumen sesi harus menghapus chunk dari pencarian sesi tersebut tanpa memengaruhi index FAISS dokumen bawaan maupun sesi lain.
5. **Rate limit / error LLM saat menjalankan `evaluate.py` pada 20 Q&A × beberapa konfigurasi:** `evaluate.py` harus mendukung jeda ringan/retry pada HTTP 429 dan menyimpan hasil parsial atau terstruktur ke `evaluation/results.json` & `evaluation/results.csv` tanpa crash di tengah jalan.

---

### Task 1: Explicit Preprocessing, PyMuPDF Extraction & Dual Chunking (`fixed` vs `recursive`)

**Files:**
- Modify: `app/parsers.py`
- Modify: `requirements.txt` (add `faiss-cpu`, `pymupdf`)
- Test: `tests/test_parsers.py`

**Interfaces:**
- Produces in `app/parsers.py`:
  - `CHUNKING_STRATEGIES = ("fixed", "recursive")`
  - `preprocess_text(text: str) -> list[str]` (explicit case folding, punctuation removal, tokenizing)
  - `chunk_text_fixed(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]`
  - `chunk_text_recursive(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]` (splits by `\n\n`, then `\n`, then sentence boundaries `.!? `, then word fallback)
  - `chunk_text(text: str, chunk_size: int = 500, overlap: int = 100, strategy: str = "recursive") -> list[str]` (backward-compatible default; raises `ValueError` for unknown strategy)
  - `parse_document(filename: str, content: bytes) -> str` (uses `pymupdf.open(stream=content, filetype="pdf")` for `.pdf`)

- [ ] **Step 1: Write failing tests in `tests/test_parsers.py`**
  Add tests:
  - `test_preprocess_text_case_folding_and_tokenizing`: asserts `preprocess_text("Keamanan ISO-27001, Bab 2!") == ["keamanan", "iso", "27001", "bab", "2"]`.
  - `test_recursive_chunking_preserves_paragraphs_and_differs_from_fixed`: feeds multi-paragraph text and asserts both `chunk_text(..., strategy="fixed")` and `chunk_text(..., strategy="recursive")` return non-empty bounded chunks, recursive splits cleanly on paragraph boundaries, and unknown strategy raises `ValueError`.
- [ ] **Step 2: Run test to verify RED**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_parsers.py -v`
  Expected: FAIL (`ImportError: cannot import name 'preprocess_text'`)
- [ ] **Step 3: Implement `preprocess_text`, `chunk_text_fixed`, `chunk_text_recursive`, updated `chunk_text`, and `pymupdf` PDF parser in `app/parsers.py`**
  Update `requirements.txt` to include `faiss-cpu>=1.8.0` and `pymupdf>=1.24.0`.
- [ ] **Step 4: Run test to verify GREEN**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_parsers.py -v`
  Expected: PASS
- [ ] **Step 5: Commit**
  `git add app/parsers.py requirements.txt tests/test_parsers.py && git commit -m "feat: add explicit preprocessing, pymupdf extraction, and recursive vs fixed chunking"`

---

### Task 2: Persistent FAISS Vector DB, BM25 Hybrid Search & `ingest.py` / `rag_pipeline.py`

**Files:**
- Create: `app/vector_store.py`
- Modify: `app/rag.py`
- Create: `ingest.py`
- Create: `rag_pipeline.py`
- Test: `tests/test_rag.py`

**Interfaces:**
- Consumes: `parse_document`, `chunk_text`, `preprocess_text`, `CHUNKING_STRATEGIES` from `app/parsers.py`
- Produces in `app/vector_store.py`:
  - `FAISSIndexWrapper`: wraps `faiss.IndexFlatIP(dim)` with `add(vectors)`, `search(query_vec, top_k)`, `save(dir_path, chunks, manifest)`, and `load(dir_path)`
  - `BM25Scorer(tokenized_docs: list[list[str]], k1: float = 1.5, b: float = 0.75)` with `score(query_tokens: list[str]) -> np.ndarray`
- Produces in `app/rag.py`:
  - `RetrievedChunk` extended with optional fields `dense_score: float = 0.0`, `bm25_score: float = 0.0` (keeping `score` as final ranking score for full backward compatibility)
  - `RAGStore` supporting `chunking_strategy: str = "recursive"`, `index_dir: Path | None = None`, `search(session_id: str, query: str, mode: str = "hybrid", alpha: float = 0.7) -> list[RetrievedChunk]`, `load_or_build_default_docs(docs_dir: Path) -> dict[str, int]`, and `get_stats(session_id: str) -> dict[str, object]` (document count, chunk count, total words, total tokens, chunking strategy, vector db type `"FAISS (IndexFlatIP)"`)
- Produces in `ingest.py`:
  - `ingest_directory(docs_dir: Path, index_root: Path, strategies: tuple[str, ...] = ("fixed", "recursive"), embedder: Embedder | None = None) -> dict[str, dict[str, int]]` + CLI `python ingest.py`
- Produces in `rag_pipeline.py`:
  - Clean facade exposing `RAGPipeline` / `RAGStore`, `SentenceTransformerEmbedder`, `LLMClient` matching D.1 deliverable structure

- [ ] **Step 1: Write failing tests in `tests/test_rag.py`**
  Add tests (keeping all 3 existing tests intact):
  - `test_faiss_persistence_and_manifest_invalidation(tmp_path)`: builds index in `tmp_path`, reloads without re-encoding (`encode` call count stays 0 on cache hit), and rebuilds when a new file is added to `docs_dir`.
  - `test_hybrid_search_boosts_keyword_match_without_passing_out_of_domain`: asserts `mode="hybrid"` ranks exact technical term match (e.g., `"COBIT 2019"`) higher than dense-only tie, and still returns `[]` when `dense_score < similarity_threshold` on out-of-domain queries.
  - `test_store_stats_report_faiss_and_token_counts`: verifies `get_stats()` returns `vector_db == "FAISS (IndexFlatIP)"`, `chunking_strategy`, `total_words > 0`, `total_tokens > 0`.
- [ ] **Step 2: Run tests to verify RED**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_rag.py -v`
  Expected: FAIL
- [ ] **Step 3: Implement `app/vector_store.py`, upgrade `app/rag.py`, and create `ingest.py` & `rag_pipeline.py`**
  In hybrid search: compute FAISS dense scores (`dense_scores`) and BM25 scores (`bm25_scores`), normalize BM25 to `[0, 1]` by dividing by `max(bm25_scores)` when non-zero, compute `final = alpha * dense + (1 - alpha) * bm25_norm`, and gate candidates with `dense_score >= similarity_threshold` so out-of-domain queries are never falsely admitted by stopwords.
- [ ] **Step 4: Run tests to verify GREEN**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_rag.py -v`
  Expected: PASS
- [ ] **Step 5: Commit**
  `git add app/vector_store.py app/rag.py ingest.py rag_pipeline.py tests/test_rag.py && git commit -m "feat: add persistent FAISS vector DB, BM25 hybrid search, ingest and pipeline modules"`

---

### Task 3: Grounding Prompt with Inline Citations & Baseline LLM Mode

**Files:**
- Modify: `app/llm.py`
- Test: `tests/test_llm.py`

**Interfaces:**
- Produces in `app/llm.py`:
  - Updated `SYSTEM_PROMPT` requiring inline source citations (`[nama_file]`) for every factual claim grounded in the retrieved chunks.
  - `generate_baseline_answer(question: str) -> str`: answers directly using the LLM **without** RAG context (used strictly for the Baseline vs RAG ablation study in `evaluate.py`).
  - `judge_rag_response(question: str, context: str, answer: str, ground_truth: str) -> dict[str, float]`: structured JSON LLM-as-judge returning `{"faithfulness": float, "answer_relevance": float}` in `[0.0, 1.0]` with retry on HTTP 429.

- [ ] **Step 1: Write failing tests in `tests/test_llm.py`**
  Add tests:
  - `test_system_prompt_requires_inline_citations`: asserts `"sitasi"` or `"[nama_file]"` appears in `SYSTEM_PROMPT`.
  - `test_generate_baseline_answer_sends_no_context`: mocks `httpx.MockTransport` and verifies request body does not contain `"Konteks dokumen:"`.
  - `test_judge_rag_response_parses_scores`: mocks JSON response `{"faithfulness": 0.9, "answer_relevance": 0.85}` and verifies floats are returned clamped to `[0.0, 1.0]`.
- [ ] **Step 2: Run tests to verify RED**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_llm.py -v` (outside sandbox if async event loop hangs)
  Expected: FAIL (`AttributeError: 'LLMClient' object has no attribute 'generate_baseline_answer'`)
- [ ] **Step 3: Update `app/llm.py` with inline citation prompt, `generate_baseline_answer`, `judge_rag_response`, and 429 retry helper**
- [ ] **Step 4: Run tests to verify GREEN**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_llm.py tests/test_llm_security.py tests/test_llm_parts.py -v`
  Expected: PASS
- [ ] **Step 5: Commit**
  `git add app/llm.py tests/test_llm.py && git commit -m "feat: enforce inline citations, add baseline LLM mode and evaluator judge"`

---

### Task 4: FastAPI Endpoints Upgrade & `app.py` Entrypoint

**Files:**
- Modify: `app/config.py`
- Modify: `app/main.py`
- Create: `app.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Produces in `app/config.py`:
  - Add `index_dir: Path` (`BASE_DIR / "data" / "index"`) and `evaluation_dir: Path` (`BASE_DIR / "evaluation"`) to `Settings`.
- Produces in `app/main.py`:
  - `ChatRequest` extended with optional `chunking_strategy: Literal["fixed", "recursive"] = "recursive"` and `retrieval_mode: Literal["dense", "hybrid"] = "hybrid"`
  - `SourceItem` extended with `dense_score: float = 0.0`, `bm25_score: float = 0.0`
  - `GET /api/stats` -> returns dataset, chunk, preprocessing token stats, active chunking strategies (`fixed` & `recursive`), and Vector DB info
  - `GET /api/evaluation` -> returns `evaluation/summary.json` if available, else `{"available": false}`
  - Lifespan loads/builds persistent FAISS stores for both `fixed` and `recursive` strategies so switching in the UI is instant; uploaded session docs are indexed into both stores for that session.
- Produces in `app.py`:
  - Exports `app` from `app.main` and runs `uvicorn.run("app.main:app", host="127.0.0.1", port=8000)` when executed directly.

- [ ] **Step 1: Write failing tests in `tests/test_api.py`**
  Add tests:
  - `test_stats_and_evaluation_endpoints`: verifies `GET /api/stats` returns `vector_db`, `strategies`, `total_words`, `total_tokens`, and `GET /api/evaluation` returns 200.
  - `test_chat_accepts_strategy_and_retrieval_mode`: posts `{"question": "Apa itu RAG?", "chunking_strategy": "fixed", "retrieval_mode": "hybrid"}` and verifies 200 + `dense_score` & `bm25_score` fields in `sources`.
- [ ] **Step 2: Run tests to verify RED**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_api.py -v`
  Expected: FAIL (`404` on `/api/stats`)
- [ ] **Step 3: Update `app/config.py`, `app/main.py`, and create `app.py`**
- [ ] **Step 4: Run tests to verify GREEN**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest tests/test_api.py tests/test_config.py tests/test_config_security.py -v`
  Expected: PASS
- [ ] **Step 5: Commit**
  `git add app/config.py app/main.py app.py tests/test_api.py && git commit -m "feat: add dual-strategy FAISS stores, stats/eval endpoints, and app.py entrypoint"`

---

### Task 5: Interactive Dashboard UI (Keamanan Informasi + RAG Controls + Eval Summary)

**Files:**
- Modify: `static/index.html`
- Modify: `static/styles.css`
- Modify: `static/app.js`

**Interfaces:**
- Consumes: `GET /api/stats`, `GET /api/evaluation`, `POST /api/chat` (sending `chunking_strategy` and `retrieval_mode`).

- [ ] **Step 1: Update `static/index.html` & `static/styles.css`**
  - Update domain title & sample questions to **Analisis Jurnal Keamanan Informasi** (e.g., *"Bagaimana strategi melawan serangan ransomware?"*, *"Bandingkan penerapan ISO 27001 dan COBIT 2019 pada jurnal."*, *"Bagaimana resep memasak nasi goreng?"* as an easy demo button for out-of-domain refusal).
  - Add compact **Dashboard RAG Controls & Stats** strip in header/sidebar:
    - Metrics cards: Jumlah Dokumen, Total Kata, Total Chunk, Vector DB (`FAISS`).
    - Selectors: Strategi Chunking (`Recursive` vs `Fixed-Size`) & Mode Retrieval (`Hybrid BM25+Dense` vs `Dense Only`).
    - Expandable **Ringkasan Evaluasi & Ablasi** panel populated from `/api/evaluation` once `evaluate.py` has run.
- [ ] **Step 2: Update `static/app.js`**
  - Fetch `/api/stats` and `/api/evaluation` on startup (and refresh `/api/stats` after upload/delete or strategy toggle).
  - Pass selected `chunking_strategy` and `retrieval_mode` to `POST /api/chat`.
  - Show `Skor Hybrid`, `Dense`, and `BM25` inside each source card in **"Lihat Sumber & Skor Kemiripan"**.
- [ ] **Step 3: Run full pytest suite to verify zero regressions**
  Run: `C:\Users\Spectre32\AppData\Local\Python\pythoncore-3.14-64\python.exe -m pytest -q`
  Expected: All tests PASS
- [ ] **Step 4: Commit**
  `git add static/index.html static/styles.css static/app.js && git commit -m "feat: upgrade browser dashboard with RAG stats, strategy/hybrid controls, and eval summary"`

---

### Task 6: 20-Q&A Ground Truth Dataset, `evaluate.py`, Ingestion, Ablation Run & README

**Files:**
- Create: `evaluation/qa_dataset.json`
- Create: `evaluate.py`
- Create: `tests/test_evaluate.py`
- Modify: `README.md`
- Modify: `.gitignore` (ignore `data/index/` or keep it? Ignore `data/index/` in git so large binary FAISS files don't bloat git, while `python ingest.py` rebuilds it in seconds; keep `evaluation/qa_dataset.json`, `evaluation/results.csv`, `evaluation/results.json`, `evaluation/summary.json` tracked!)

**Interfaces:**
- Produces in `evaluation/qa_dataset.json`:
  - 20 entries: `id`, `category` (`"single_hop"` × 10, `"multi_hop"` × 5, `"out_of_domain"` × 5), `question`, `ground_truth`, `expected_sources` (list of exact PDF filenames from `data/default_docs/`, empty `[]` for `out_of_domain`).
- Produces in `evaluate.py`:
  - `compute_recall_at_k(retrieved_files: list[str], expected_files: list[str]) -> float`
  - `compute_context_precision(retrieved_files: list[str], expected_files: list[str]) -> float`
  - `compute_out_of_domain_accuracy(answer: str, sources: list, is_ood: bool) -> float`
  - CLI `python evaluate.py` running 4 ablation configurations across all 20 Q&A:
    1. `baseline_no_rag` (LLM tanpa RAG)
    2. `rag_fixed_dense` (Fixed-Size Chunking + Dense FAISS)
    3. `rag_recursive_dense` (Recursive Chunking + Dense FAISS)
    4. `rag_recursive_hybrid` (Recursive Chunking + Hybrid BM25 + FAISS)
  - Writes `evaluation/results.json`, `evaluation/results.csv`, and `evaluation/summary.json`.

- [ ] **Step 1: Write failing unit tests in `tests/test_evaluate.py`**
  Test `compute_recall_at_k`, `compute_context_precision`, `compute_out_of_domain_accuracy`, and dataset schema validation (exact 20 items: 10 `single_hop`, 5 `multi_hop`, 5 `out_of_domain`, every `expected_source` exists in `data/default_docs/`).
- [ ] **Step 2: Inspect abstracts/key findings of the 20 PDFs in `data/default_docs/` and author `evaluation/qa_dataset.json`**
  Ensure every ground truth answer and expected source filename comes directly from actual text extracted from those 20 PDFs.
- [ ] **Step 3: Implement `evaluate.py` and run `pytest tests/test_evaluate.py -v`**
  Expected: PASS
- [ ] **Step 4: Run `python ingest.py` to build persistent FAISS indexes (`fixed` & `recursive`) for all 20 PDFs**
  Expected: Both `data/index/fixed/` and `data/index/recursive/` created with stats printed.
- [ ] **Step 5: Run `python evaluate.py` to execute the real 20-Q&A ablation benchmark against Gemini API**
  Expected: `evaluation/results.csv`, `evaluation/results.json`, and `evaluation/summary.json` generated with complete quantitative metrics for all 4 configurations.
- [ ] **Step 6: Update `README.md` with new architecture, FAISS + BM25 Hybrid details, `ingest.py` / `evaluate.py` commands, and real ablation table; run full `pytest -q` and commit**
