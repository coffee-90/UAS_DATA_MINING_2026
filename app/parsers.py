import csv
import io
from pathlib import Path
import re

from docx import Document
import pymupdf
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".csv", ".docx", ".txt"}
CHUNKING_STRATEGIES = ("fixed", "recursive")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class DocumentParseError(Exception):
    """Raised when a document cannot be parsed or has unsupported format."""


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_text(text: str) -> list[str]:
    """Explicit NLP preprocessing: case folding, punctuation removal, and tokenizing."""
    folded = text.lower()
    return _TOKEN_RE.findall(folded)


def _parse_pdf(content: bytes) -> str:
    pages: list[str] = []
    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            pages = [page.get_text("text") or "" for page in doc]
    except Exception:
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


def chunk_text_fixed(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Fixed-size sliding-window chunking respecting word boundaries."""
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


def _recursive_split(text: str, separators: tuple[str, ...], chunk_size: int) -> list[str]:
    if len(text) <= chunk_size or not separators:
        return [text]

    sep = separators[0]
    if sep not in text:
        return _recursive_split(text, separators[1:], chunk_size)

    raw_parts = text.split(sep)
    segments: list[str] = []
    for idx, part in enumerate(raw_parts):
        piece = part.strip()
        if not piece:
            continue
        if sep in (". ", "! ", "? ") and idx < len(raw_parts) - 1:
            piece = f"{piece}{sep[0]}"
        if len(piece) > chunk_size:
            segments.extend(_recursive_split(piece, separators[1:], chunk_size))
        else:
            segments.append(piece)
    return segments


def chunk_text_recursive(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Recursive structure-aware chunking by paragraph, line, sentence, then word."""
    cleaned = _normalize_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    units = _recursive_split(cleaned, ("\n\n", "\n", ". ", "! ", "? ", " "), chunk_size)
    chunks: list[str] = []
    current = ""

    for unit in units:
        if len(unit) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(chunk_text_fixed(unit, chunk_size=chunk_size, overlap=overlap))
            continue

        candidate = f"{current}\n\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:].strip() if overlap > 0 else ""
                if tail and " " in tail:
                    tail = tail.split(" ", 1)[1].strip()
                current = f"{tail} {unit}".strip() if tail and len(tail) + len(unit) + 1 <= chunk_size else unit
            else:
                current = unit

    if current:
        chunks.append(current)
    return chunks


def chunk_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 100,
    strategy: str = "recursive",
) -> list[str]:
    """Split text using the requested chunking strategy ('fixed' or 'recursive')."""
    if strategy == "fixed":
        return chunk_text_fixed(text, chunk_size=chunk_size, overlap=overlap)
    if strategy == "recursive":
        return chunk_text_recursive(text, chunk_size=chunk_size, overlap=overlap)
    raise ValueError(f"Strategi chunking '{strategy}' tidak didukung. Pilih: {CHUNKING_STRATEGIES}")
