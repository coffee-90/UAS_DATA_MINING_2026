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


def test_system_prompt_requires_inline_citations():
    from app.llm import SYSTEM_PROMPT

    assert "sitasi" in SYSTEM_PROMPT.lower()
    assert "[" in SYSTEM_PROMPT and "]" in SYSTEM_PROMPT


def test_generate_baseline_answer_sends_no_context():
    captured: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request.content)
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "Jawaban baseline."}]}}]},
        )

    client = LLMClient(
        provider="gemini",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(handler),
    )
    ans = asyncio.run(client.generate_baseline_answer("Apa itu ISO 27001?"))
    assert ans == "Jawaban baseline."
    assert b"Konteks dokumen:" not in captured[0]


def test_judge_rag_response_parses_scores():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": '```json\n{"faithfulness": 0.92, "answer_relevance": 0.88}\n```'}
                            ]
                        }
                    }
                ]
            },
        )

    client = LLMClient(
        provider="gemini",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(handler),
    )
    scores = asyncio.run(
        client.judge_rag_response(
            question="Apa itu ISO 27001?",
            context="ISO 27001 adalah standar keamanan informasi.",
            answer="ISO 27001 adalah standar keamanan informasi [jurnal.pdf].",
            ground_truth="Standar manajemen keamanan informasi.",
        )
    )
    assert scores["faithfulness"] == pytest.approx(0.92)
    assert scores["answer_relevance"] == pytest.approx(0.88)


def test_parse_retry_delay_and_429_recovery(monkeypatch):
    from app.llm import _parse_retry_delay

    assert _parse_retry_delay("Gemini API error 429: Please retry in 30.46s.", 0) == pytest.approx(31.46)
    assert _parse_retry_delay("Gemini API error 429: rate limit", 0) >= 5.0

    slept: list[float] = []

    async def fake_sleep(sec: float) -> None:
        slept.append(sec)

    monkeypatch.setattr("app.llm.asyncio.sleep", fake_sleep)
    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return httpx.Response(429, json={"error": {"message": "Quota exceeded. Please retry in 12.5s."}})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "Berhasil."}]}}]})

    client = LLMClient(
        provider="gemini",
        api_key="test-key",
        model="gemini-3.5-flash-lite",
        transport=httpx.MockTransport(handler),
    )
    ans = asyncio.run(client.generate_baseline_answer("Tes 429"))
    assert ans == "Berhasil."
    assert attempts["n"] == 2
    assert slept == [pytest.approx(13.5)]
