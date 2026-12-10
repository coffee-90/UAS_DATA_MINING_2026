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
