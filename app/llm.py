import httpx

from app.rag import RetrievedChunk

SYSTEM_PROMPT = (
    "Kamu adalah asisten chatbot RAG yang ramah, jelas, dan jujur untuk masyarakat umum. "
    "Jawablah pertanyaan pengguna HANYA berdasarkan potongan konteks dokumen yang diberikan. "
    "Jika konteks tidak cukup untuk menjawab pertanyaan, katakan dengan jujur bahwa informasi "
    "tersebut tidak ditemukan di dokumen yang tersedia, tanpa mengarang atau berspekulasi. "
    "Gunakan bahasa yang sama dengan pertanyaan pengguna (umumnya bahasa Indonesia)."
)


class LLMConfigError(Exception):
    """Raised when LLM API credentials or provider config are missing/invalid."""


class LLMRequestError(Exception):
    """Raised when the upstream LLM API fails or returns an unexpected response."""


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

        async with httpx.AsyncClient(timeout=45.0, transport=self._transport) as client:
            if self.provider == "gemini":
                return await self._call_gemini(client, messages, temperature)
            if self.provider == "groq":
                return await self._call_groq(client, messages, temperature)
            raise LLMConfigError(f"Provider LLM '{self.provider}' tidak didukung (gunakan gemini atau groq).")

    async def _call_gemini(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        temperature: float,
    ) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model}:generateContent?key={self.api_key}"
        )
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
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            raise LLMRequestError(f"Gagal memanggil Gemini API: {exc}") from exc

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
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            raise LLMRequestError(f"Gagal memanggil Groq API: {exc}") from exc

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
        """Generate a grounded answer from retrieved chunks and recent conversation history."""
        context_blocks = [
            f"[{i + 1}] Sumber: {c.filename} (Skor: {c.score:.2f})\n{c.text}"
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
