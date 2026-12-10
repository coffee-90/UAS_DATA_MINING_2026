from app.config import get_settings


def test_default_settings(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    settings = get_settings()
    assert settings.llm_provider == "gemini"
    assert settings.embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert settings.max_upload_mb == 10
    assert settings.similarity_threshold == 0.25
    assert settings.top_k == 4
    assert settings.max_history_turns == 6
