# Chatbot Transformer RAG

Chatbot tanya-jawab dokumen berbasis **RAG (Retrieval-Augmented Generation)** yang berjalan di browser.
Proyek tugas akhir mata kuliah **Data Mining**. Pengguna bisa mengunggah dokumen (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`)
atau memakai dokumen bawaan, lalu bertanya dalam bahasa alami. Setiap jawaban disertai **sumber kutipan dan skor kemiripan**
sehingga proses pencarian informasinya transparan.

## Cara Menjalankan

```bash
pip install -r requirements.txt
copy .env.example .env        # lalu isi LLM_API_KEY
python -m uvicorn app.main:app --port 8000
```

Buka http://localhost:8000. Saat pertama dijalankan, model embedding (~470 MB) diunduh otomatis.

### Konfigurasi (`.env`)

| Variabel | Default | Keterangan |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` atau `groq` |
| `LLM_API_KEY` | - | API key penyedia LLM (wajib untuk chat) |
| `LLM_MODEL` | `gemini-3.5-flash-lite` | Untuk Groq mis. `llama-3.3-70b-versatile` |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-MiniLM-L12-v2` | Model Transformer lokal |
| `MAX_UPLOAD_MB` | `10` | Batas ukuran file |
| `SIMILARITY_THRESHOLD` | `0.2` | Skor cosine minimum agar potongan dipakai |
| `TOP_K` | `4` | Jumlah potongan teratas yang diambil |
| `MAX_HISTORY_TURNS` | `6` | Giliran percakapan yang diingat per sesi |
| `SESSION_TTL_SECONDS` | `3600` | Sesi tidak aktif dibersihkan setelah waktu ini |

> Jangan commit file `.env`. File ini sudah ada di `.gitignore`.

## Pipeline Data Mining

```mermaid
flowchart LR
    A[Dokumen PDF/MD/CSV/DOCX/TXT] --> B[Ekstraksi & Preprocessing]
    B --> C[Chunking 500 karakter, overlap 100]
    C --> D[Transformer Embedding<br/>MiniLM multilingual, 384 dim]
    D --> E[(Vektor per sesi)]
    Q[Pertanyaan] --> R[Query Rewriting<br/>pakai riwayat chat]
    R --> S[Embedding pertanyaan]
    S --> T[Cosine Similarity top-k]
    E --> T
    T -->|skor >= threshold| U[LLM: jawaban dari konteks]
    T -->|tidak ada| V[Jawaban jujur: tidak ditemukan]
    U --> W[Jawaban + sumber + skor]
```

1. **Ekstraksi & preprocessing** (`app/parsers.py`): teks diambil dari tiap format dan dinormalisasi. Baris CSV diubah menjadi `kolom: nilai`.
   PDF hasil scan (tanpa teks) ditolak dengan pesan yang jelas.
2. **Chunking**: teks dipecah ±500 karakter dengan overlap ±100 agar konteks tidak terputus, dengan batas kata dijaga.
3. **Transformer embedding** (`app/rag.py`): tiap potongan diubah menjadi vektor 384 dimensi oleh `sentence-transformers`, lalu dinormalisasi (L2).
4. **Retrieval**: karena vektor sudah ternormalisasi, *cosine similarity* dihitung sebagai dot product (`numpy`). Diambil `top_k` potongan dengan skor di atas threshold.
5. **Query rewriting** (percakapan multi-turn): pertanyaan lanjutan seperti "jelaskan lebih detail" ditulis ulang menjadi kueri mandiri memakai riwayat chat sebelum dicari.
6. **Generasi jawaban** (`app/llm.py`): LLM diminta menjawab **hanya** dari potongan konteks. Jika tidak ada potongan relevan, LLM tidak dipanggil
   dan sistem menjawab bahwa informasi tidak ditemukan (mencegah halusinasi).

## Struktur Proyek

```
app/          config.py, parsers.py, rag.py, llm.py, main.py (FastAPI)
static/       index.html, styles.css, app.js (antarmuka browser)
data/default_docs/   dokumen bawaan
tests/        pytest
docs/superpowers/    dokumen desain dan rencana implementasi
```

## API

| Endpoint | Fungsi |
|---|---|
| `GET /api/health` | Status server dan konfigurasi LLM |
| `GET /api/documents` | Dokumen bawaan + unggahan sesi |
| `POST /api/documents/upload` | Unggah satu atau beberapa file |
| `DELETE /api/documents/{doc_id}` | Hapus dokumen unggahan (dokumen bawaan: 403) |
| `POST /api/chat` | Tanya-jawab; mengembalikan `answer`, `rewritten_query`, `sources` |
| `POST /api/chat/reset` | Hapus riwayat percakapan sesi |

Sesi dibedakan lewat header `X-Session-ID` (UUID yang dibuat browser).

## Pengujian

```bash
python -m pytest -q
```

## Batasan

- Data sesi disimpan di memori server, jadi hilang saat server restart.
- Tidak ada OCR: PDF hasil scan gambar tidak didukung.
- Jawaban bergantung pada kualitas LLM eksternal dan perlu koneksi internet.
