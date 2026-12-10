import httpx

from app.llm import LLMClient, LLMRequestError
import asyncio
import pytest


def test_gemini_error_does_not_leak_api_key():
    secret = "SECRET-KEY-123"

    def handler(request: httpx.Request) -> httpx.Response:
        assert secret not in str(request.url)
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    client = LLMClient(
        provider="gemini",
        api_key=secret,
        model="gemini-x",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(LLMRequestError) as exc:
        asyncio.run(client.generate_answer("q", [], []))
    assert secret not in str(exc.value)
    assert "404" in str(exc.value)
