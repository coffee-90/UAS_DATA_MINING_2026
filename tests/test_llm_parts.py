import asyncio

import httpx

from app.llm import LLMClient


def test_gemini_joins_all_text_parts():
    def handler(request: httpx.Request) -> httpx.Response:
        parts = [{"text": "Halo! "}, {"text": "Perpustakaan buka 08.00-16.00."}]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": parts}}]})

    client = LLMClient(
        provider="gemini",
        api_key="k",
        model="m",
        transport=httpx.MockTransport(handler),
    )
    answer = asyncio.run(client.generate_answer("q", [], []))
    assert "08.00-16.00" in answer
