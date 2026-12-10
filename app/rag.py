from dataclasses import dataclass, field
import time
from typing import Protocol
import uuid

import numpy as np

from app.parsers import chunk_text, parse_document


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


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    filename: str
    chunk_count: int
    is_default: bool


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


class RAGStore:
    """In-memory vector store and session manager for RAG retrieval."""

    def __init__(
        self,
        embedder: Embedder,
        similarity_threshold: float = 0.25,
        top_k: int = 4,
        max_history_turns: int = 6,
        session_ttl_seconds: int = 3600,
    ) -> None:
        self._embedder = embedder
        self.similarity_threshold = similarity_threshold
        self.top_k = top_k
        self.max_history_turns = max_history_turns
        self.session_ttl_seconds = session_ttl_seconds
        self._default_docs: dict[str, _StoredDoc] = {}
        self._sessions: dict[str, _SessionState] = {}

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
    ) -> DocumentInfo:
        text = parse_document(filename, content)
        pieces = chunk_text(text)
        embeddings = _normalize_rows(self._embedder.encode(pieces))
        doc_id = uuid.uuid4().hex[:12]
        info = DocumentInfo(
            doc_id=doc_id,
            filename=filename,
            chunk_count=len(pieces),
            is_default=is_default,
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
        stored = _StoredDoc(info=info, chunks=records, embeddings=embeddings)

        if is_default:
            self._default_docs[doc_id] = stored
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

    def search(self, session_id: str, query: str) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query:
            return []

        session = self._get_session(session_id)
        active_docs = list(self._default_docs.values()) + list(session.docs.values())
        if not active_docs:
            return []

        all_chunks: list[ChunkRecord] = []
        matrix_parts: list[np.ndarray] = []
        for doc in active_docs:
            all_chunks.extend(doc.chunks)
            matrix_parts.append(doc.embeddings)

        matrix = np.vstack(matrix_parts)
        query_vec = _normalize_rows(self._embedder.encode([cleaned_query]))[0]
        scores = matrix @ query_vec

        ranked_indices = np.argsort(scores)[::-1]
        results: list[RetrievedChunk] = []
        for idx in ranked_indices[: self.top_k]:
            score = float(scores[idx])
            if score < self.similarity_threshold:
                continue
            chunk = all_chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    filename=chunk.filename,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    score=round(score, 4),
                    is_default=chunk.is_default,
                )
            )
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
