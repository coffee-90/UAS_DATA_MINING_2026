# Chatbot Transformer RAG — Analisis Jurnal Penelitian Keamanan Informasi

Aplikasi chatbot tanya-jawab dokumen berbasis **Arsitektur Transformer & RAG (Retrieval-Augmented Generation)** yang berjalan di browser, dirancang sebagai proyek Capstone UAS Magister Teknik Informatika (S2) mata kuliah **Data Mining / NLP**.

## Fitur Utama

- **Corpus Domain Spesifik:** 20 jurnal penelitian PDF bidang **Keamanan Informasi** (`data/default_docs/`, total **77.170 kata** / **80.602 token**) + dukungan unggah mandiri multi-format (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`, maks. 10 MB) per sesi secara terisolasi.
- **Preprocessing NLP Eksplisit (`app/parsers.py`):** Ekstraksi teks PDF via `PyMuPDF` (fallback `pypdf`), normalisasi teks, *case folding*, penghapusan tanda baca, dan *tokenizing*.
- **Perbandingan 2 Strategi Chunking:**
  - `fixed` — *Fixed-Size Sliding Window* (500 karakter, overlap 100; 1.546 chunk).
  - `recursive` — *Recursive Structure-Aware Chunking* berbasis paragraf/kalimat (500 karakter, overlap 100; 1.606 chunk).
- **Vector Database Lokal Persisten (`app/vector_store.py`):** Indeks **FAISS (`IndexFlatIP`)** dengan vektor 384 dimensi L2-normalized dari model Transformer lokal `paraphrase-multilingual-MiniLM-L12-v2`, tersimpan persisten di `data/index/{strategy}/` dengan *manifest invalidation* otomatis.
- **Optimasi Lanjutan:**
  - **Hybrid Search (BM25 + FAISS Dense Vector):** Menggabungkan skor leksikal Okapi BM25 berbasis token hasil preprocessing dengan skor semantik cosine similarity FAISS (`alpha = 0.7`), serta dapat dibandingkan langsung dengan mode *Dense Only* di dashboard.
  - **Conversational Memory (Multi-Turn):** Menyimpan 6 giliran percakapan terakhir per sesi dengan *query rewriting* sebelum retrieval.
- **Prompt Grounding & Sitasi Inline (`app/llm.py`):** Memaksa model menjawab hanya dari konteks dengan sitasi `[nama_file]` langsung di teks jawaban serta menolak pertanyaan *out-of-domain* secara jujur.
- **Dashboard Web Interaktif (`static/`):** Menampilkan statistik korpus, pemilih strategi chunking & mode retrieval, panel sumber kutipan dengan skor Hybrid/Dense/BM25, dan ringkasan hasil evaluasi ablasi.
- **Modul Evaluasi Akademik (`evaluate.py`):** Pengujian otomatis 20 pasang Q&A *ground truth* (10 *single-hop*, 5 *multi-hop*, 5 *out-of-domain*) dengan metrik *Recall@K*, *Context Precision*, *Faithfulness*, *Answer Relevance*, *OOD Refusal Accuracy*, dan *Citation Rate*.

## Cara Menjalankan

```bash
pip install -r requirements.txt
copy .env.example .env        # isi LLM_API_KEY (Gemini atau Groq)

# 1. Bangun indeks FAISS persisten (fixed & recursive)
python ingest.py

# 2. Jalankan server web dashboard
python app.py
# atau: python -m uvicorn app.main:app --port 8000
```

Buka `http://localhost:8000` di browser.

> **Catatan Windows:** Jika perintah `python` mengarah ke *App execution alias* Microsoft Store, jalankan menggunakan path lengkap interpreter Python (mis. `C:\Users\<user>\AppData\Local\Python\pythoncore-3.14-64\python.exe app.py`).

### Menjalankan Evaluasi 20 Q&A & Analisis Ablasi

```bash
python evaluate.py
```

Hasil disimpan ke `evaluation/results.csv`, `evaluation/results.json`, dan `evaluation/summary.json` (otomatis tampil di panel evaluasi Dashboard UI).

## Arsitektur Pipeline RAG

```mermaid
flowchart LR
    A[20 Jurnal PDF + Upload User] --> B[Ekstraksi PyMuPDF / DOCX / CSV]
    B --> C[Preprocessing: Case Folding & Tokenizing]
    C --> D1[Fixed-Size Chunking]
    C --> D2[Recursive Chunking]
    D1 & D2 --> E[Transformer Embedding<br/>MiniLM-L12-v2, 384-dim]
    E --> F[(FAISS IndexFlatIP Persisten)]
    C --> G[(Okapi BM25 Index)]
    Q[Pertanyaan User] --> R[Query Rewriting Multi-Turn]
    R --> S[Embedding + Tokenizing Query]
    S --> T[Hybrid Search: 0.7 Dense + 0.3 BM25]
    F --> T
    G --> T
    T -->|dense >= threshold| U[LLM Grounded + Sitasi Inline]
    T -->|tidak relevan| V[Penolakan Jujur Out-of-Domain]
    U --> W[Jawaban + Panel Sumber & Skor]
```

## Hasil Evaluasi Kuantitatif & Analisis Ablasi (20 Q&A)

Dataset uji `evaluation/qa_dataset.json`: 10 *single-hop*, 5 *multi-hop*, 5 *out-of-domain* (`top_k = 4`, `SIMILARITY_THRESHOLD = 0.45`, model embedding `paraphrase-multilingual-MiniLM-L12-v2`, generator `gemini-3.5-flash-lite`, `error_count = 0`).

| Konfigurasi | Recall@4 | Recall Single-Hop | Recall Multi-Hop | Context Precision | Faithfulness | Answer Relevance | OOD Refusal | Citation Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_no_rag` (Tanpa RAG) | - | - | - | - | 45.0% | 33.8% | 0.0% | 0.0% |
| `rag_fixed_dense` | 90.0% | 100.0% | 70.0% | 81.7% | 95.0% | 82.0% | **100.0%** | **100.0%** |
| `rag_recursive_dense` | **96.7%** | **100.0%** | **90.0%** | 91.7% | **100.0%** | **91.3%** | **100.0%** | **100.0%** |
| `rag_recursive_hybrid` (BM25+FAISS) | 90.0% | **100.0%** | 70.0% | **93.3%** | **100.0%** | 91.0% | **100.0%** | **100.0%** |

**Temuan Utama:**
1. **RAG vs Baseline LLM:** Penambahan RAG meningkatkan *Faithfulness* dari 45.0% menjadi **100.0%**, *Answer Relevance* dari 33.8% menjadi **91.3%**, *Citation Rate* dari 0.0% menjadi **100.0%**, dan *Out-of-Domain Refusal* dari 0.0% menjadi **100.0%** (seluruh 5 pertanyaan jebakan ditolak langsung di gerbang threshold `0.45` tanpa memanggil LLM).
2. **Recursive vs Fixed-Size Chunking:** *Recursive Chunking* menjaga keutuhan batas paragraf/kalimat sehingga *Recall Multi-Hop* naik dari 70.0% menjadi **90.0%**, *Context Precision* naik dari 81.7% menjadi **91.7%**, dan *Answer Relevance* naik dari 82.0% menjadi **91.3%**.
3. **Hybrid Search (BM25 + Dense) vs Dense Only:** Kombinasi BM25 + FAISS meraih *Context Precision* tertinggi (**93.3%**) dengan *Faithfulness* **100.0%** dan *Answer Relevance* **91.0%**, dengan trade-off kecil pada *Recall Multi-Hop* (70.0%) ketika istilah leksikal pada satu dokumen sangat dominan.

## Struktur Proyek

```text
app.py                Entrypoint utama server web FastAPI
ingest.py             CLI & modul ingestion korpus ke FAISS persisten
rag_pipeline.py       Facade arsitektur RAG (FAISS, BM25, Embedder, LLM)
evaluate.py           Script evaluasi 20 Q&A dan eksperimen ablasi
app/
  config.py           Konfigurasi environment (.env)
  parsers.py          Ekstraksi dokumen, preprocessing, & dual chunking
  vector_store.py     Wrapper FAISS IndexFlatIP persisten & Okapi BM25
  rag.py              RAGStore, manajemen sesi, & hybrid retrieval
  llm.py              Klien Gemini/Groq, grounding sitasi, baseline & judge
  main.py             Endpoint REST FastAPI & static dashboard mount
static/               Antarmuka dashboard browser (HTML/CSS/JS)
data/default_docs/    20 jurnal penelitian Keamanan Informasi (PDF)
evaluation/           qa_dataset.json, results.csv, results.json, summary.json
tests/                Unit & integration tests (pytest)
```

## Pengujian Otomatis

```bash
python -m pytest -v
```
