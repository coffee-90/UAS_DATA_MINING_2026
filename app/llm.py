import asyncio
import json
import re

import httpx

from app.rag import RetrievedChunk

SYSTEM_PROMPT = (
    "Kamu adalah asisten chatbot RAG analisis jurnal penelitian yang akurat, jelas, dan jujur. "
    "Jawablah pertanyaan pengguna HANYA berdasarkan potongan konteks dokumen yang diberikan. "
    "WAJIB sertakan sitasi sumber dokumen secara langsung di dalam jawaban dengan format "
    "[nama_file] pada setiap klaim atau fakta yang dikutip. "
    "Jika konteks tidak cukup untuk menjawab pertanyaan, katakan dengan jujur bahwa informasi "
    "tersebut tidak ditemukan di dokumen yang tersedia, tanpa mengarang atau berspekulasi. "
    "Gunakan bahasa yang sama dengan pertanyaan pengguna (umumnya bahasa Indonesia). "
    "Langsung jawab tanpa sapaan pembuka seperti 'Halo!' dan sertakan semua detail penting "
    "dari konteks (mis. angka, metode, temuan, atau jam operasional)."
)

BASELINE_SYSTEM_PROMPT = (
    "Kamu adalah asisten AI. Jawablah pertanyaan pengguna secara ringkas dan jelas dalam bahasa "
    "Indonesia berdasarkan pengetahuan umum yang kamu miliki, tanpa sapaan pembuka."
)

JUDGE_SYSTEM_PROMPT = (
    "Kamu adalah penilai objektif sistem RAG. Berikan skor 0.0 sampai 1.0 untuk dua metrik:\n"
    "1. faithfulness: seberapa patuh jawaban terhadap konteks (1.0 jika semua klaim didukung konteks "
    "atau menolak dengan jujur saat konteks kosong/tidak relevan; 0.0 jika mengarang di luar konteks).\n"
    "2. answer_relevance: seberapa tepat dan lengkap jawaban menjawab pertanyaan dibandingkan ground_truth.\n"
    "Balas HANYA dengan JSON valid: {\"faithfulness\": 0.0, \"answer_relevance\": 0.0}"
)

_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_RETRY_HINT_RE = re.compile(r"retry in\s+(\d+(?:\.\d+)?)s", re.IGNORECASE)
_BACKOFF_SECONDS = (5.0, 15.0, 35.0, 60.0)


def _parse_retry_delay(error_msg: str, attempt: int) -> float:
    """Parse upstream retry delay hint or fall back to exponential backoff."""
    match = _RETRY_HINT_RE.search(error_msg)
    if match:
        return round(float(match.group(1)) + 1.0, 2)
    return _BACKOFF_SECONDS[min(attempt, len(_BACKOFF_SECONDS) - 1)]


class LLMConfigError(Exception):
    """Raised when LLM API credentials or provider config are missing/invalid."""


class LLMRequestError(Exception):
    """Raised when the upstream LLM API fails or returns an unexpected response."""


def _raise_for_status(resp: httpx.Response, provider: str) -> None:
    """Raise LLMRequestError with status and API message only (never the URL/key)."""
    if resp.status_code < 400:
        return
    try:
        detail = resp.json()["error"]["message"]
    except (KeyError, TypeError, ValueError):
        detail = resp.reason_phrase
    raise LLMRequestError(f"{provider} API error {resp.status_code}: {detail}")


def _clamp01(value: object) -> float:
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return round(max(0.0, min(1.0, num)), 4)


class LLMClient:
    """Async client for external LLM providers (Gemini and Groq)."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.provider = provider.lower()
        self.api_key = api_key.strip()
        self.model = model
        self._transport = transport

    def is_configured(self) -> bool:
        return bool(self.api_key)

    async def _call_llm(self, messages: list[dict[str, str]], temperature: float = 0.2) -> str:
        if not self.api_key:
            raise LLMConfigError(
                "LLM_API_KEY belum diatur di file .env. Silakan isi API key Gemini atau Groq."
            )

        max_attempts = 5
        for attempt in range(max_attempts):
            async with httpx.AsyncClient(timeout=45.0, transport=self._transport) as client:
                try:
                    if self.provider == "gemini":
                        return await self._call_gemini(client, messages, temperature)
                    if self.provider == "groq":
                        return await self._call_groq(client, messages, temperature)
                    raise LLMConfigError(
                        f"Provider LLM '{self.provider}' tidak didukung (gunakan gemini atau groq)."
                    )
                except LLMRequestError as exc:
                    if "error 429" in str(exc) and attempt < max_attempts - 1:
                        await asyncio.sleep(_parse_retry_delay(str(exc), attempt))
                        continue
                    raise
        raise LLMRequestError("Melebihi batas percobaan pemanggilan LLM.")

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent"
        )
        headers = {"x-goog-api-key": self.api_key}
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in messages
            if m["role"] != "system"
        ]
        payload: dict = {
            "contents": contents,
            "generationConfig": {"temperature": temperature},
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"Gagal terhubung ke Gemini API ({type(exc).__name__}).") from None
        _raise_for_status(resp, "Gemini")
        try:
            parts = resp.json()["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, ValueError):
            raise LLMRequestError("Gemini API mengembalikan respons tanpa jawaban.") from None

    async def _call_groq(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        try:
            resp = await client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"Gagal terhubung ke Groq API ({type(exc).__name__}).") from None
        _raise_for_status(resp, "Groq")
        try:
            return resp.json()["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, ValueError):
            raise LLMRequestError("Groq API mengembalikan respons tanpa jawaban.") from None

    async def rewrite_query(self, question: str, history: list[dict[str, str]]) -> str:
        """Condense a follow-up question into a standalone search query using recent history."""
        if not history or not self.api_key:
            return question

        recent = history[-6:]
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in recent)
        messages = [
            {
                "role": "system",
                "content": (
                    "Tulis ulang pertanyaan terakhir pengguna menjadi satu kalimat pertanyaan "
                    "yang berdiri sendiri dan jelas untuk pencarian dokumen, berdasarkan riwayat "
                    "percakapan. Jangan menjawab pertanyaannya; cukup kembalikan kalimat kueri saja."
                ),
            },
            {
                "role": "user",
                "content": f"Riwayat percakapan:\n{history_text}\n\nPertanyaan terbaru: {question}",
            },
        ]
        try:
            rewritten = await self._call_llm(messages, temperature=0.0)
            return rewritten or question
        except LLMRequestError:
            return question

    async def generate_answer(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        history: list[dict[str, str]],
    ) -> str:
        """Generate a grounded answer with inline citations from retrieved chunks."""
        context_blocks = [
            f"[{i + 1}] Sumber: [{c.filename}] (Chunk #{c.chunk_index + 1}, Skor: {c.score:.2f})\n{c.text}"
            for i, c in enumerate(chunks)
        ]
        context_text = "\n\n---\n\n".join(context_blocks)

        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Konteks dokumen:\n{context_text}\n\n"
                    f"Pertanyaan pengguna: {question}"
                ),
            }
        )
        return await self._call_llm(messages, temperature=0.2)

    async def generate_baseline_answer(self, question: str) -> str:
        """Generate a plain LLM answer without RAG context (for ablation baseline)."""
        messages = [
            {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
        return await self._call_llm(messages, temperature=0.2)

    async def judge_rag_response(
        self,
        question: str,
        context: str,
        answer: str,
        ground_truth: str,
    ) -> dict[str, float]:
        """Score faithfulness and answer_relevance via LLM-as-judge."""
        prompt = (
            f"Pertanyaan: {question}\n\n"
            f"Ground truth: {ground_truth}\n\n"
            f"Konteks ditemukan: {context or '(tidak ada konteks)'}\n\n"
            f"Jawaban sistem: {answer}"
        )
        raw = await self._call_llm(
            [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
        )
        match = _JSON_BLOCK_RE.search(raw)
        if not match:
            return {"faithfulness": 0.0, "answer_relevance": 0.0}
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return {"faithfulness": 0.0, "answer_relevance": 0.0}
        return {
            "faithfulness": _clamp01(parsed.get("faithfulness", 0.0)),
            "answer_relevance": _clamp01(parsed.get("answer_relevance", 0.0)),
        }
