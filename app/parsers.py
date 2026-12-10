import csv
import io
from pathlib import Path
import re

from docx import Document
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".csv", ".docx", ".txt"}


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed or has unsupported format."""


def _normalize_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_pdf(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise DocumentParseError("File PDF tidak dapat dibaca atau rusak.") from exc

    combined = _normalize_text("\n\n".join(pages))
    if not combined:
        raise DocumentParseError(
            "PDF tidak memiliki teks yang dapat diekstrak (kemungkinan hasil scan gambar)."
        )
    return combined


def _parse_docx(content: bytes) -> str:
    try:
        doc = Document(io.BytesIO(content))
    except Exception as exc:
        raise DocumentParseError("File DOCX tidak dapat dibaca atau rusak.") from exc

    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return _normalize_text("\n".join(parts))


def _parse_csv(content: bytes) -> str:
    text = content.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    if not rows:
        return ""

    headers = [h.strip() for h in rows[0]]
    lines: list[str] = []
    if len(rows) > 1 and all(headers):
        for row in rows[1:]:
            pairs = [
                f"{headers[i]}: {row[i].strip()}"
                for i in range(min(len(headers), len(row)))
                if row[i].strip()
            ]
            if pairs:
                lines.append(", ".join(pairs))
    else:
        lines.extend(" | ".join(cell.strip() for cell in row) for row in rows)
    return _normalize_text("\n".join(lines))


def parse_document(filename: str, content: bytes) -> str:
    """Extract and normalize text from supported document formats."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentParseError(f"Format '{ext or 'tanpa ekstensi'}' tidak didukung. Gunakan: {supported}")

    if ext == ".pdf":
        extracted = _parse_pdf(content)
    elif ext == ".docx":
        extracted = _parse_docx(content)
    elif ext == ".csv":
        extracted = _parse_csv(content)
    else:
        extracted = _normalize_text(content.decode("utf-8", errors="replace"))

    if not extracted:
        raise DocumentParseError(f"Dokumen '{filename}' kosong dan tidak memiliki teks.")
    return extracted


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks while respecting word boundaries."""
    cleaned = _normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    step_back = min(overlap, max(chunk_size // 2, 0))
    chunks: list[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = cleaned.rfind(" ", start, end)
            if split_at > start + chunk_size // 3:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= length:
            break
        start = max(end - step_back, start + 1)

    return chunks
