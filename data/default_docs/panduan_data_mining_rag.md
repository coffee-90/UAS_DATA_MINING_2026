# Panduan Singkat Data Mining & Chatbot RAG

## Apa itu Data Mining?
Data Mining adalah proses menemukan pola, hubungan, atau informasi berharga dari kumpulan data berukuran besar menggunakan teknik statistik, pembelajaran mesin (*machine learning*), dan pemrosesan bahasa alami (*Natural Language Processing*).

## Bagaimana Chatbot RAG Bekerja?
Retrieval-Augmented Generation (RAG) menggabungkan dua tahap utama:

1. **Ekstraksi & Preprocessing Dokumen:** Dokumen seperti PDF, Markdown, CSV, dan DOCX dibersihkan teksnya lalu dipecah menjadi potongan-potongan kecil (*chunks*) agar konteksnya tetap terfokus.
2. **Transformer Embedding:** Setiap potongan teks diubah menjadi vektor numerik berdimensi tinggi oleh model Transformer (`paraphrase-multilingual-MiniLM-L12-v2`). Teks dengan makna serupa memiliki posisi vektor yang berdekatan.
3. **Pencarian Kemiripan (Cosine Similarity):** Ketika pengguna bertanya, pertanyaan juga diubah menjadi vektor, lalu dibandingkan dengan seluruh vektor potongan dokumen menggunakan *Cosine Similarity*.
4. **Generasi Jawaban:** Potongan teks dengan skor kemiripan tertinggi dikirim sebagai konteks ke Large Language Model (LLM) untuk menghasilkan jawaban yang akurat dan berdasarkan sumber.

## Tips Mengunggah Dokumen
- Format yang didukung: `.pdf`, `.md`, `.csv`, `.docx`, dan `.txt` (maksimal 10 MB per file).
- Untuk file PDF, pastikan berisi teks yang dapat diseleksi (bukan hasil scan gambar tanpa OCR).
- Klik tombol **"Lihat Sumber & Skor Kemiripan"** di bawah jawaban chatbot untuk memeriksa potongan dokumen dan nilai *cosine similarity*-nya.
