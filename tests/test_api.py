from fastapi.testclient import TestClient
import numpy as np

from app.llm import LLMClient, LLMConfigError
from app.main import create_app
from app.rag import RAGStore, RetrievedChunk


class FakeEmbedder:
    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array(
                [
                    1.0 if "rag" in tl else 0.0,
                    1.0 if "kampus" in tl else 0.0,
                    0.01,
                ],
                dtype=np.float32,
            )
            v /= np.linalg.norm(v)
            vecs.append(v)
        return np.vstack(vecs)


class FakeLLM(LLMClient):
    def __init__(self, configured: bool = True) -> None:
        super().__init__(provider="gemini", api_key="key" if configured else "", model="test")
        self.calls: list[tuple[str, int]] = []

    async def rewrite_query(self, question: str, history: list[dict[str, str]]) -> str:
        if history and "lanjut" in question.lower():
            return "rag lebih detail"
        return question

    async def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]],
    ) -> str:
        if not self.api_key:
            raise LLMConfigError("LLM_API_KEY belum diatur.")
        self.calls.append((question, len(chunks)))
        return f"Jawaban berdasarkan {chunks[0].filename}."


def _build_client(configured: bool = True) -> TestClient:
    store = RAGStore(embedder=FakeEmbedder(), similarity_threshold=0.5, top_k=4)
    store.add_document(None, "panduan.md", b"RAG adalah Retrieval-Augmented Generation.", is_default=True)
    app = create_app(store=store, llm_client=FakeLLM(configured=configured))
    return TestClient(app)


def test_health_and_default_documents():
    client = _build_client()
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    docs = client.get("/api/documents", headers={"X-Session-ID": "s1"})
    assert docs.status_code == 200
    assert len(docs.json()) == 1
    assert docs.json()[0]["is_default"] is True


def test_upload_validation_and_session_isolation():
    client = _build_client()
    bad_ext = client.post(
        "/api/documents/upload",
        headers={"X-Session-ID": "s1"},
        files={"files": ("bad.exe", b"123", "application/octet-stream")},
    )
    assert bad_ext.status_code == 400

    too_big = client.post(
        "/api/documents/upload",
        headers={"X-Session-ID": "s1"},
        files={"files": ("big.txt", b"a" * (11 * 1024 * 1024), "text/plain")},
    )
    assert too_big.status_code == 400

    ok = client.post(
        "/api/documents/upload",
        headers={"X-Session-ID": "s1"},
        files={"files": ("kampus.txt", b"Info jadwal kampus.", "text/plain")},
    )
    assert ok.status_code == 200
    assert len(client.get("/api/documents", headers={"X-Session-ID": "s1"}).json()) == 2
    assert len(client.get("/api/documents", headers={"X-Session-ID": "s2"}).json()) == 1


def test_delete_default_doc_forbidden():
    client = _build_client()
    default_id = client.get("/api/documents", headers={"X-Session-ID": "s1"}).json()[0]["doc_id"]
    res = client.delete(f"/api/documents/{default_id}", headers={"X-Session-ID": "s1"})
    assert res.status_code == 403


def test_chat_out_of_context_and_multi_turn():
    client = _build_client()
    miss = client.post(
        "/api/chat",
        headers={"X-Session-ID": "s1"},
        json={"question": "Bagaimana cara memasak rendang?"},
    )
    assert miss.status_code == 200
    assert miss.json()["sources"] == []
    assert "tidak ditemukan" in miss.json()["answer"].lower()

    hit = client.post(
        "/api/chat",
        headers={"X-Session-ID": "s1"},
        json={"question": "Apa itu RAG?"},
    )
    assert hit.status_code == 200
    assert len(hit.json()["sources"]) == 1
    assert hit.json()["sources"][0]["filename"] == "panduan.md"

    followup = client.post(
        "/api/chat",
        headers={"X-Session-ID": "s1"},
        json={"question": "Jelaskan lanjut"},
    )
    assert followup.status_code == 200
    assert followup.json()["rewritten_query"] == "rag lebih detail"
    assert len(followup.json()["sources"]) == 1


def test_chat_missing_api_key_returns_503():
    client = _build_client(configured=False)
    res = client.post(
        "/api/chat",
        headers={"X-Session-ID": "s1"},
        json={"question": "Apa itu RAG?"},
    )
    assert res.status_code == 503


def test_stats_and_evaluation_endpoints():
    client = _build_client()
    stats = client.get("/api/stats", headers={"X-Session-ID": "s1"})
    assert stats.status_code == 200
    body = stats.json()
    assert body["vector_db"] == "FAISS (IndexFlatIP)"
    assert body["document_count"] == 1
    assert body["total_words"] > 0
    assert body["total_tokens"] > 0
    assert "strategies" in body

    eval_res = client.get("/api/evaluation")
    assert eval_res.status_code == 200


def test_chat_accepts_strategy_and_retrieval_mode():
    client = _build_client()
    res = client.post(
        "/api/chat",
        headers={"X-Session-ID": "s1"},
        json={
            "question": "Apa itu RAG?",
            "chunking_strategy": "recursive",
            "retrieval_mode": "hybrid",
        },
    )
    assert res.status_code == 200
    src = res.json()["sources"][0]
    assert "dense_score" in src
    assert "bm25_score" in src
