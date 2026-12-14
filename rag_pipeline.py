"""High-level RAG pipeline facade combining FAISS retrieval, BM25 hybrid search, and LLM generation."""

from app.llm import LLMClient, LLMConfigError, LLMRequestError
from app.parsers import CHUNKING_STRATEGIES, chunk_text, parse_document, preprocess_text
from app.rag import DocumentInfo, Embedder, RAGStore, RetrievedChunk, SentenceTransformerEmbedder
from app.vector_store import BM25Scorer, FAISSIndexWrapper

__all__ = [
    "BM25Scorer",
    "CHUNKING_STRATEGIES",
    "DocumentInfo",
    "Embedder",
    "FAISSIndexWrapper",
    "LLMClient",
    "LLMConfigError",
    "LLMRequestError",
    "RAGStore",
    "RetrievedChunk",
    "SentenceTransformerEmbedder",
    "chunk_text",
    "parse_document",
    "preprocess_text",
]
