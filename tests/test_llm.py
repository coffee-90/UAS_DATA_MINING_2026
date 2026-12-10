import asyncio

import httpx
import pytest

from app.llm import LLMClient, LLMConfigError
from app.rag import RetrievedChunk


def test_missing_api_key_raises_config_error():
    client = LLMClient(provider="gemini", api_key="", model="gemini-2.5-flash")
    with pytest.raises(LLMConfigError):
        asyncio.run(client.generate_answer("Apa itu RAG?", [], []))


def test_rewrite_skips_when_no_history():
    client = LLMClient(provider="gemini", api_key="key", model="gemini-2.5-flash")
    assert asyncio.run(client.rewrite_query("Apa itu RAG?", [])) == "Apa itu RAG?"


def test_groq_generate_answer_parses_response():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "RAG adalah teknik retrieval."}}]},
        )

    client = LLMClient(
        provider="groq",
        api_key="test-key",
        model="llama-3.3-70b-versatile",
        transport=httpx.MockTransport(handler),
    )
    chunks = [RetrievedChunk("doc.md", 0, "RAG menggabungkan retrieval dan LLM.", 0.9, True)]
    answer = asyncio.run(client.generate_answer("Apa itu RAG?", chunks, []))
    assert "RAG" in answer
