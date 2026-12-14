import numpy as np
import pytest

from app.rag import RAGStore


class FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array(
                [
                    1.0 if "kucing" in tl else 0.0,
                    1.0 if "anjing" in tl else 0.0,
                    1.0 if "mining" in tl else 0.0,
                    0.01,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


def test_session_isolation_and_default_docs():
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.25, top_k=4)
    default_doc = store.add_document(None, "default.md", b"Data mining adalah proses.", is_default=True)
    doc_a = store.add_document("sess-a", "kucing.txt", b"Kucing suka ikan.")

    assert len(store.list_documents("sess-a")) == 2
    assert len(store.list_documents("sess-b")) == 1

    with pytest.raises(PermissionError):
        store.delete_document("sess-a", default_doc.doc_id)

    assert store.delete_document("sess-a", doc_a.doc_id) is True
    assert len(store.list_documents("sess-a")) == 1


def test_search_respects_similarity_threshold():
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.5, top_k=4)
    store.add_document(None, "kucing.txt", b"Kucing adalah hewan lucu.", is_default=True)

    hits = store.search("sess-a", "ceritakan tentang kucing")
    assert len(hits) == 1
    assert hits[0].filename == "kucing.txt"
    assert hits[0].score >= 0.5

    no_hits = store.search("sess-a", "resep nasi goreng")
    assert no_hits == []


def test_history_keeps_recent_turns_and_resets():
    store = RAGStore(embedder=FakeEmbedder(), max_history_turns=2)
    for i in range(4):
        store.append_history("sess-a", "user", f"q{i}")
        store.append_history("sess-a", "assistant", f"a{i}")
    hist = store.get_history("sess-a")
    assert len(hist) == 4
    assert hist[0]["content"] == "q2"
    store.reset_history("sess-a")
    assert store.get_history("sess-a") == []


class CountingEmbedder(FakeEmbedder):
    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        return super().encode(texts)


def test_faiss_persistence_and_manifest_invalidation(tmp_path):
    docs_dir = tmp_path / "docs"
    index_dir = tmp_path / "index"
    docs_dir.mkdir()
    (docs_dir / "jurnal1.md").write_text("Data mining keamanan informasi dan kucing.", encoding="utf-8")

    emb1 = CountingEmbedder()
    store1 = RAGStore(embedder=emb1, similarity_threshold=0.2, top_k=4, chunking_strategy="recursive", index_dir=index_dir)
    store1.load_or_build_default_docs(docs_dir)
    assert emb1.calls == 1

    emb2 = CountingEmbedder()
    store2 = RAGStore(embedder=emb2, similarity_threshold=0.2, top_k=4, chunking_strategy="recursive", index_dir=index_dir)
    store2.load_or_build_default_docs(docs_dir)
    assert emb2.calls == 0
    assert len(store2.list_documents("s1")) == 1

    (docs_dir / "jurnal2.md").write_text("Anjing penjaga jaringan komputer.", encoding="utf-8")
    emb3 = CountingEmbedder()
    store3 = RAGStore(embedder=emb3, similarity_threshold=0.2, top_k=4, chunking_strategy="recursive", index_dir=index_dir)
    store3.load_or_build_default_docs(docs_dir)
    assert emb3.calls >= 1
    assert len(store3.list_documents("s1")) == 2


def test_hybrid_search_boosts_keyword_match_and_blocks_out_of_domain():
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.5, top_k=4)
    store.add_document(None, "a.txt", b"Data mining umum di perusahaan.", is_default=True)
    store.add_document(None, "b.txt", b"Data mining audit COBIT 2019 rumah sakit.", is_default=True)

    hits = store.search("sess-a", "audit data mining COBIT 2019", mode="hybrid")
    assert len(hits) == 2
    assert hits[0].filename == "b.txt"
    assert hits[0].bm25_score > 0
    assert hits[0].dense_score >= 0.5

    ood = store.search("sess-a", "resep soto ayam tradisional", mode="hybrid")
    assert ood == []


def test_store_stats_report_faiss_and_token_counts():
    store = RAGStore(embedder=FakeEmbedder(), chunking_strategy="fixed")
    store.add_document(None, "jurnal.md", b"Keamanan ISO 27001 sistem informasi.", is_default=True)
    stats = store.get_stats("sess-a")
    assert stats["vector_db"] == "FAISS (IndexFlatIP)"
    assert stats["chunking_strategy"] == "fixed"
    assert stats["document_count"] == 1
    assert stats["total_words"] >= 5
    assert stats["total_tokens"] >= 5
