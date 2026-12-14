from dataclasses import asdict, dataclass, field
from pathlib import Path
import time
from typing import Protocol
import uuid

import numpy as np

from app.parsers import (
    CHUNKING_STRATEGIES,
    DocumentParseError,
    SUPPORTED_EXTENSIONS,
    chunk_text,
    parse_document,
    preprocess_text,
)
from app.vector_store import BM25Scorer, FAISSIndexWrapper


@dataclass(frozen=True)
class ChunkRecord:
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    is_default: bool


@dataclass(frozen=True)
class RetrievedChunk:
    filename: str
    chunk_index: int
    text: str
    score: float
    is_default: bool
    dense_score: float = 0.0
    bm25_score: float = 0.0


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    filename: str
    chunk_count: int
    is_default: bool
    word_count: int = 0
    token_count: int = 0


class Embedder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""


class SentenceTransformerEmbedder:
    """Local Transformer embedder backed by sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


@dataclass
class _StoredDoc:
    info: DocumentInfo
    chunks: list[ChunkRecord]
    tokens: list[list[str]]
    embeddings: np.ndarray


@dataclass
class _SessionState:
    docs: dict[str, _StoredDoc] = field(default_factory=dict)
    history: list[dict[str, str]] = field(default_factory=list)
    last_seen: float = field(default_factory=time.monotonic)


def _normalize_rows(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def _build_manifest(docs_dir: Path, strategy: str) -> list[dict[str, object]]:
    items: list[dict[str, object]] = []
    if not docs_dir.exists():
        return items
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            stat = path.stat()
            items.append(
                {
                    "filename": path.name,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                    "strategy": strategy,
                }
            )
    return items


class RAGStore:
    """FAISS-backed vector store + BM25 hybrid search and session manager."""

    def __init__(
        self,
        embedder: Embedder,
        similarity_threshold: float = 0.25,
        top_k: int = 4,
        max_history_turns: int = 6,
        session_ttl_seconds: int = 3600,
        chunking_strategy: str = "recursive",
        index_dir: Path | None = None,
    ) -> None:
        if chunking_strategy not in CHUNKING_STRATEGIES:
            raise ValueError(f"Strategi chunking tidak valid: {chunking_strategy}")
        self._embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.max_history_turns = max_history_turns
        self.session_ttl_seconds = session_ttl_seconds
        self.chunking_strategy = chunking_strategy
        self.index_dir = index_dir
        self._default_docs: dict[str, _StoredDoc] = {}
        self._default_faiss = FAISSIndexWrapper()
        self._default_chunks: list[ChunkRecord] = []
        self._default_tokens: list[list[str]] = []
        self._default_bm25 = BM25Scorer([])
        self._sessions: dict[str, _SessionState] = {}

    def _rebuild_default_index(self) -> None:
        self._default_chunks = []
        self._default_tokens = []
        vectors: list[np.ndarray] = []
        for doc in self._default_docs.values():
            self._default_chunks.extend(doc.chunks)
            self._default_tokens.extend(doc.tokens)
            vectors.append(doc.embeddings)

        self._default_faiss = FAISSIndexWrapper()
        if vectors:
            self._default_faiss.add(np.vstack(vectors))
        self._default_bm25 = BM25Scorer(self._default_tokens)

    def load_or_build_default_docs(self, docs_dir: Path) -> dict[str, int]:
        """Load persistent FAISS index if manifest matches, otherwise ingest and persist."""
        expected_manifest = _build_manifest(docs_dir, self.chunking_strategy)
        strategy_dir = self.index_dir / self.chunking_strategy if self.index_dir else None

        if strategy_dir is not None:
            loaded = FAISSIndexWrapper.load(strategy_dir)
            if loaded is not None:
                faiss_idx, metadata, saved_manifest = loaded
                if saved_manifest == expected_manifest:
                    self._restore_default_from_cache(faiss_idx, metadata)
                    return {
                        "documents": len(self._default_docs),
                        "chunks": len(self._default_chunks),
                        "from_cache": 1,
                    }

        self._default_docs.clear()
        if docs_dir.exists():
            for path in sorted(docs_dir.iterdir()):
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    try:
                        self.add_document(None, path.name, path.read_bytes(), is_default=True)
                    except DocumentParseError:
                        continue

        if strategy_dir is not None and self._default_chunks:
            metadata = {
                "docs": [asdict(d.info) for d in self._default_docs.values()],
                "chunks": [asdict(c) for c in self._default_chunks],
            }
            self._default_faiss.save(strategy_dir, metadata, expected_manifest)

        return {
            "documents": len(self._default_docs),
            "chunks": len(self._default_chunks),
            "from_cache": 0,
        }

    def _restore_default_from_cache(
        self,
        faiss_idx: FAISSIndexWrapper,
        metadata: dict[str, object],
    ) -> None:
        self._default_docs.clear()
        all_vectors = faiss_idx.reconstruct_all()
        docs_meta = [DocumentInfo(**d) for d in metadata["docs"]]  # type: ignore[index]
        chunks_meta = [ChunkRecord(**c) for c in metadata["chunks"]]  # type: ignore[index]

        by_doc: dict[str, list[tuple[int, ChunkRecord]]] = {}
        for idx, chunk in enumerate(chunks_meta):
            by_doc.setdefault(chunk.doc_id, []).append((idx, chunk))

        for info in docs_meta:
            entries = by_doc.get(info.doc_id, [])
            indices = [i for i, _ in entries]
            doc_chunks = [c for _, c in entries]
            doc_tokens = [preprocess_text(c.text) for c in doc_chunks]
            doc_vecs = all_vectors[indices] if indices else np.zeros((0, 0), dtype=np.float32)
            self._default_docs[info.doc_id] = _StoredDoc(
                info=info,
                chunks=doc_chunks,
                tokens=doc_tokens,
                embeddings=doc_vecs,
            )

        self._default_faiss = faiss_idx
        self._default_chunks = chunks_meta
        self._default_tokens = [preprocess_text(c.text) for c in chunks_meta]
        self._default_bm25 = BM25Scorer(self._default_tokens)

    def _cleanup_expired(self) -> None:
        if self.session_ttl_seconds <= 0:
            return
        now = time.monotonic()
        expired = [
            sid
            for sid, state in self._sessions.items()
            if now - state.last_seen > self.session_ttl_seconds
        ]
        for sid in expired:
            del self._sessions[sid]

    def _get_session(self, session_id: str) -> _SessionState:
        self._cleanup_expired()
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState()
            self._sessions[session_id] = state
        else:
            state.last_seen = time.monotonic()
        return state

    def add_document(
        self,
        session_id: str | None,
        filename: str,
        content: bytes,
        is_default: bool = False,
        doc_id: str | None = None,
    ) -> DocumentInfo:
        text = parse_document(filename, content)
        pieces = chunk_text(text, strategy=self.chunking_strategy)
        embeddings = _normalize_rows(self._embedder.encode(pieces))
        chunk_tokens = [preprocess_text(piece) for piece in pieces]
        doc_id = doc_id or uuid.uuid4().hex[:12]
        info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            chunk_count=len(pieces),
            is_default=is_default,
            word_count=len(text.split()),
            token_count=len(preprocess_text(text)),
        )
        records = [
            ChunkRecord(
                doc_id=doc_id,
                filename=filename,
                chunk_index=idx,
                text=piece,
                is_default=is_default,
            )
            for idx, piece in enumerate(pieces)
        ]
        stored = _StoredDoc(
            info=info,
            chunks=records,
            tokens=chunk_tokens,
            embeddings=embeddings,
        )

        if is_default:
            self._default_docs[doc_id] = stored
            self._rebuild_default_index()
        else:
            if not session_id:
                raise ValueError("session_id wajib diisi untuk dokumen unggahan.")
            self._get_session(session_id).docs[doc_id] = stored

        return info

    def list_documents(self, session_id: str) -> list[DocumentInfo]:
        docs = [d.info for d in self._default_docs.values()]
        session = self._get_session(session_id)
        docs.extend(d.info for d in session.docs.values())
        return docs

    def delete_document(self, session_id: str, doc_id: str) -> bool:
        if doc_id in self._default_docs:
            raise PermissionError("Dokumen bawaan tidak dapat dihapus oleh pengunjung.")
        session = self._get_session(session_id)
        return session.docs.pop(doc_id, None) is not None

    def get_stats(self, session_id: str) -> dict[str, object]:
        docs = self.list_documents(session_id)
        return {
            "vector_db": "FAISS (IndexFlatIP)",
            "chunking_strategy": self.chunking_strategy,
            "document_count": len(docs),
            "default_document_count": len(self._default_docs),
            "session_document_count": len(docs) - len(self._default_docs),
            "chunk_count": sum(d.chunk_count for d in docs),
            "total_words": sum(d.word_count for d in docs),
            "total_tokens": sum(d.token_count for d in docs),
        }

    def search(
        self,
        session_id: str,
        query: str,
        mode: str = "hybrid",
        alpha: float = 0.7,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        session = self._get_session(session_id)
        query_vec = _normalize_rows(self._embedder.encode([cleaned_query]))[0]

        chunks: list[ChunkRecord] = list(self._default_chunks)
        dense_parts: list[np.ndarray] = []
        if self._default_chunks:
            dense_parts.append(self._default_faiss.search_all(query_vec))

        session_tokens: list[list[str]] = []
        if session.docs:
            sess_vecs: list[np.ndarray] = []
            for doc in session.docs.values():
                chunks.extend(doc.chunks)
                session_tokens.extend(doc.tokens)
                sess_vecs.append(doc.embeddings)
            sess_faiss = FAISSIndexWrapper()
            sess_faiss.add(np.vstack(sess_vecs))
            dense_parts.append(sess_faiss.search_all(query_vec))

        if not chunks:
            return []

        dense_scores = np.concatenate(dense_parts) if len(dense_parts) > 1 else dense_parts[0]
        if mode == "hybrid":
            query_tokens = preprocess_text(cleaned_query)
            if session_tokens:
                bm25 = BM25Scorer(self._default_tokens + session_tokens)
            else:
                bm25 = self._default_bm25
            raw_bm25 = bm25.score(query_tokens)
            max_bm25 = float(raw_bm25.max()) if raw_bm25.size > 0 else 0.0
            norm_bm25 = raw_bm25 / max_bm25 if max_bm25 > 0 else np.zeros_like(raw_bm25)
            final_scores = alpha * dense_scores + (1.0 - alpha) * norm_bm25
        else:
            raw_bm25 = np.zeros_like(dense_scores)
            final_scores = dense_scores

        ranked_indices = np.argsort(final_scores)[::-1]
        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            i = int(idx)
            d_score = float(dense_scores[i])
            if d_score < self.similarity_threshold:
                continue
            chunk = chunks[i]
            results.append(
                RetrievedChunk(
                    filename=chunk.filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=round(float(final_scores[i]), 4),
                    is_default=chunk.is_default,
                    dense_score=round(d_score, 4),
                    bm25_score=round(float(raw_bm25[i]), 4),
                )
            )
            if len(results) >= self.top_k:
                break
        return results

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        return list(self._get_session(session_id).history)

    def append_history(self, session_id: str, role: str, content: str) -> None:
        session = self._get_session(session_id)
        session.history.append({"role": role, "content": content})
        max_messages = self.max_history_turns * 2
        if max_messages > 0 and len(session.history) > max_messages:
            session.history = session.history[-max_messages:]

    def reset_history(self, session_id: str) -> None:
        self._get_session(session_id).history.clear()
