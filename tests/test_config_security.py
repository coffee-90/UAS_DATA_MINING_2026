from app.config import get_settings


def test_api_key_not_in_repr(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "SECRET-KEY-XYZ")
    assert "SECRET-KEY-XYZ" not in repr(get_settings())
