"""CLI and module for ingesting documents into persistent FAISS vector indexes."""

from pathlib import Path

from app.config import get_settings
from app.parsers import CHUNKING_STRATEGIES
from app.rag import Embedder, RAGStore, SentenceTransformerEmbedder


def ingest_directory(
    docs_dir: Path,
    index_root: Path,
    strategies: tuple[str, ...] = CHUNKING_STRATEGIES,
    embedder: Embedder | None = None,
) -> dict[str, dict[str, object]]:
    """Build or refresh persistent FAISS indexes for each chunking strategy."""
    cfg = get_settings()
    active_embedder = embedder or SentenceTransformerEmbedder(cfg.embedding_model)
    summary: dict[str, dict[str, object]] = {}

    for strategy in strategies:
        store = RAGStore(
            embedder=active_embedder,
            similarity_threshold=cfg.similarity_threshold,
            top_k=cfg.top_k,
            max_history_turns=cfg.max_history_turns,
            session_ttl_seconds=cfg.session_ttl_seconds,
            chunking_strategy=strategy,
            index_dir=index_root,
        )
        load_info = store.load_or_build_default_docs(docs_dir)
        stats = store.get_stats("ingest")
        summary[strategy] = {**stats, "from_cache": bool(load_info["from_cache"])}

    return summary


if __name__ == "__main__":
    settings = get_settings()
    result = ingest_directory(
        docs_dir=settings.default_docs_dir,
        index_root=settings.default_docs_dir.parent / "index",
    )
    for strat, info in result.items():
        print(
            f"[{strat}] docs={info['document_count']} chunks={info['chunk_count']} "
            f"words={info['total_words']} tokens={info['total_tokens']} "
            f"vector_db={info['vector_db']} cache={info['from_cache']}"
        )
