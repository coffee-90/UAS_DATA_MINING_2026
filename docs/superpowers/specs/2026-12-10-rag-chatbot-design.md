# Desain Sistem: Chatbot Transformer RAG Berbasis Browser

**Tanggal:** 2026-12-10  
**Status:** Siap direview oleh pemilik proyek  

---

## 1. Tujuan dan Latar Belakang (Intent & Why)
Aplikasi ini dibangun sebagai proyek **tugas akhir mata kuliah Data Mining** yang sekaligus dirancang agar dapat digunakan oleh **masyarakat umum** melalui browser.

Pengguna dapat mengunggah berbagai jenis dokumen (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`) maupun langsung mencoba dokumen bawaan yang sudah tersedia, lalu mengajukan pertanyaan dalam bahasa alami. Sistem akan mengekstrak informasi dari dokumen tersebut menggunakan *pipeline* RAG (*Retrieval-Augmented Generation*) berbasis model Transformer dan menampilkan jawaban beserta kutipan sumber dan skor kemiripannya.

---

## 2. Goals, Non-Goals, dan Anti-Goals

### Goals
- Dapat dijalankan langsung di browser melalui satu aplikasi web yang ringan di sisi perangkat pengunjung.
- Mendukung unggah multi-format: `.pdf`, `.md`, `.csv`, `.docx`, dan `.txt`.
- Menyediakan dokumen bawaan (*default knowledge base*) agar pengunjung baru dan dosen penguji dapat langsung mencoba tanpa harus menyiapkan file terlebih dahulu.
- Mendukung unggah dokumen mandiri per sesi pengunjung secara terisolasi (dokumen antar pengguna tidak bercampur).
- Menampilkan antarmuka chat yang bersih dan ramah masyarakat umum, dilengkapi panel/tombol **"Sumber & Skor Kemiripan"** untuk transparansi proses *data mining* (potongan teks, nama file, dan skor *cosine similarity*).

### Non-Goals
- Sistem autentikasi/login pengguna atau manajemen akun.
- Penyimpanan database persisten skala produksi (mis. PostgreSQL/pgvector atau cloud object storage).
- *Fine-tuning* atau pelatihan ulang bobot model Transformer/LLM.
- OCR untuk PDF hasil scan gambar (hanya PDF berbasis teks; PDF tanpa teks akan ditolak dengan pesan yang jelas).

### Anti-Goals
- Membebani browser pengunjung dengan mengunduh model Transformer/LLM ratusan MB–GB ke perangkat klien.
- Menjawab secara halusinasi ketika konteks tidak ditemukan di dokumen.
- Menampilkan jargon teknis atau metrik mentah secara memaksa di layar utama sehingga membingungkan masyarakat umum.

---

## 3. Batasan (Constraints)
- **Single-Server Simplicity:** Aplikasi dijalankan dengan satu server backend Python (FastAPI) yang sekaligus melayani file frontend statis (`HTML/CSS/JS`), sehingga mudah dijalankan saat demo lokal maupun *deployment*.
- **Transformer Lokal + API LLM:** Proses *embedding* menggunakan model Transformer lokal (`sentence-transformers`) agar aspek *data mining* berjalan transparan dan dapat dijelaskan, sedangkan generasi jawaban menggunakan API LLM eksternal (Gemini / Groq) via `.env`.
- **Isolasi Sesi:** Dokumen yang diunggah pengguna hanya berlaku untuk sesi browser tersebut (`session_id`) dan tidak terlihat oleh pengunjung lain.

---

## 4. Pendekatan yang Dipertimbangkan (Approaches)

1. **Web App (Frontend Browser + Backend Python FastAPI) — [Dipilih]**
   - *Cara kerja:* Browser menjalankan antarmuka HTML/CSS/JS modern; FastAPI menangani ekstraksi dokumen, *chunking*, *embedding* Transformer (`sentence-transformers`), pencarian *cosine similarity*, dan pemanggilan API LLM.
   - *Trade-off:* Membutuhkan server Python berjalan, tetapi paling ringan untuk perangkat masyarakat umum, parsing dokumen jauh lebih akurat, dan alur *data mining*-nya transparan.
   - *Alasan dipilih:* Paling seimbang antara kemudahan akses untuk masyarakat umum dan kekuatan demonstrasi *pipeline* Data Mining.

2. **Python Web App Serba-Satu (Streamlit / Gradio)**
   - *Cara kerja:* UI dan backend RAG ditulis dalam satu skrip Python.
   - *Trade-off:* Cepat dibuat, tetapi tampilan UI kaku dan kurang terasa seperti aplikasi publik untuk masyarakat umum.

3. **100% Client-Side di Browser (Transformers.js + WebLLM)**
   - *Cara kerja:* Seluruh parsing, embedding, dan LLM berjalan di browser pengunjung menggunakan WebGPU/WASM.
   - *Trade-off:* Tanpa biaya server/API, tetapi memaksa pengunjung mengunduh model ratusan MB–GB dan kualitas LLM mini untuk bahasa Indonesia masih terbatas.

---

## 5. Rancangan Teknis (Parts Decided & Builder Calls)

### 5.1 Struktur & Endpoint API (FastAPI)
FastAPI melayani folder `static/` di `/` serta menyediakan endpoint JSON:
- `GET /api/health` — status server, kesiapan model embedding, dan status konfigurasi API LLM.
- `GET /api/documents` — daftar dokumen aktif untuk sesi terkait (dokumen bawaan + dokumen unggahan sesi) beserta jumlah *chunk*-nya.
- `POST /api/documents/upload` — mengunggah satu atau beberapa file (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`), mengekstrak teks, melakukan *chunking*, dan menghitung *embedding*.
- `DELETE /api/documents/{doc_id}` — menghapus dokumen unggahan milik sesi (dokumen bawaan tidak dapat dihapus oleh pengunjung).
- `POST /api/chat` — menerima pertanyaan pengguna, `session_id`, dan/atau menggunakan riwayat percakapan sesi; menjalankan *query rewriting* (bila ada riwayat), *retrieval*, memanggil API LLM dengan riwayat singkat, dan mengembalikan jawaban + daftar sumber kutipan beserta skor *cosine similarity*.
- `POST /api/chat/reset` — (opsional) menghapus riwayat percakapan sesi saat pengguna ingin memulai topik baru.

*(Pilihan arsitektur oleh perancang: batas ukuran file upload, mis. maksimal 10 MB per file, agar server tetap responsif bagi pengguna umum.)*

### 5.2 Ekstraksi Dokumen, Preprocessing, & Chunking
- **PDF (`.pdf`):** Ekstraksi teks per halaman menggunakan `pypdf`. Jika tidak ada teks yang berhasil diekstrak (mis. PDF hasil scan gambar), kembalikan pesan error yang informatif.
- **Word (`.docx`):** Ekstraksi paragraf dan isi tabel menggunakan `python-docx`.
- **CSV (`.csv`):** Dibaca dengan modul `csv` / `pandas`, lalu setiap baris dikonversi menjadi format teks terstruktur (`kolom: nilai`) agar *embedding* menangkap hubungan antar kolom.
- **Markdown (`.md`) & Teks (`.txt`):** Dibaca sebagai UTF-8 dengan normalisasi spasi/baris berlebih.
- **Chunking:** Pemecahan teks menjadi potongan (*chunks*) berukuran ~500 karakter dengan *overlap* ~100 karakter (menghormati batas kata/kalimat bila memungkinkan), menyimpan metadata `doc_id`, `filename`, `chunk_index`, dan `is_default`. *(Ukuran chunk & overlap diserahkan ke builder untuk disetel agar optimal).*

### 5.3 Mesin Data Mining & Retrieval (Transformer + Cosine Similarity)
- **Model Embedding:** `sentence-transformers` dengan model multilingual `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensi, mendukung bahasa Indonesia dan Inggris), dimuat satu kali saat server menyala.
- **Pencarian Kemiripan:** Vektor *embedding* dinormalisasi (L2 norm) sehingga *cosine similarity* dihitung langsung melalui *dot product* (`numpy`).
- **Retrieval & Multi-Turn Context:**
  - Setiap sesi menyimpan riwayat percakapan terakhir (mis. 4–6 giliran terakhir di memori per `session_id`).
  - Untuk pertanyaan lanjutan (multi-turn), sistem melakukan *query rewriting* singkat menggunakan riwayat percakapan terakhir agar kata ganti atau rujukan (mis. *"poin kedua"*) menjadi kueri mandiri sebelum di-*embed* dan dicari kemiripannya.
  - Mengambil `top_k` (default `4`) potongan dengan skor tertinggi di atas ambang batas minimum (mis. `0.25`). Jika tidak ada potongan yang memenuhi ambang batas, sistem tetap jujur memberi tahu pengguna bahwa informasi tidak ditemukan di dokumen yang tersedia.

### 5.4 Generator Jawaban (API LLM)
- Menggunakan API LLM eksternal (mendukung **Gemini API** atau **Groq**, dikonfigurasi lewat `.env`: `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`).
- *System prompt* menginstruksikan LLM untuk menjawab **hanya berdasarkan konteks potongan dokumen** yang diberikan, menggunakan bahasa yang sesuai dengan pertanyaan pengguna (umumnya bahasa Indonesia), dan menolak berspekulasi jika konteks tidak mencukupi.
- Jika `LLM_API_KEY` belum diatur atau gagal dipanggil, API mengembalikan pesan error yang jelas di UI tanpa membuat aplikasi crash.

### 5.5 Isolasi Sesi & Dokumen Bawaan
- Browser membuat `session_id` (UUID di `localStorage`) dan mengirimkannya lewat header `X-Session-ID` (atau field form/JSON).
- Dokumen bawaan dimuat dari folder `data/default_docs/` saat startup dan tersedia untuk semua sesi.
- Dokumen unggahan disimpan di memori per `session_id` (dengan pembersihan otomatis/TTL sederhana agar memori tidak bocor jika banyak sesi lewat).

### 5.6 Antarmuka Browser (UI)
- Tata letak 2 kolom responsif:
  - **Sidebar Dokumen:** Daftar dokumen bawaan dan unggahan sesi, area *drag-and-drop* / tombol pilih file (`.pdf`, `.md`, `.csv`, `.docx`, `.txt`), jumlah *chunk* tiap dokumen, dan tombol hapus untuk dokumen unggahan.
  - **Area Chat Utama:** Tampilan chat bersih dengan *empty state* yang ramah masyarakat umum (termasuk contoh pertanyaan untuk dokumen bawaan).
- **Panel Transparansi RAG:** Di bawah setiap jawaban bot, terdapat tombol/akordeon **"Lihat Sumber & Skor Kemiripan"** yang secara default tertutup (agar bersih untuk pengguna awam) dan ketika dibuka menampilkan nama file sumber, skor *cosine similarity* (mis. `0.84` / `84%`), dan cuplikan teks *chunk* yang digunakan.

---

## 6. Diserahkan ke Builder
- Pemilihan warna, tipografi, dan detail styling CSS (dipastikan responsif untuk layar desktop maupun HP).
- Isi dokumen contoh bawaan di `data/default_docs/` (mis. 1–2 dokumen berbahasa Indonesia tentang panduan Data Mining / RAG atau FAQ umum agar langsung siap didemokan).
- Penyetelan angka tepat untuk ukuran *chunk*, *overlap*, `top_k`, ambang batas *similarity*, serta durasi TTL pembersihan sesi.
