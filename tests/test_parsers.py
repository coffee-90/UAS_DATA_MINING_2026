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
