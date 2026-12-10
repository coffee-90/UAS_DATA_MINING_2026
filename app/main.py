from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm import LLMClient, LLMConfigError, LLMRequestError
from app.parsers import DocumentParseError, SUPPORTED_EXTENSIONS
from app.rag import RAGStore, SentenceTransformerEmbedder

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ChatRequest(BaseModel):
    question: str


class SourceItem(BaseModel):
    filename: str
    chunk_index: int
    score: float
    text: str
    is_default: bool


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    sources: list[SourceItem]


def _load_default_docs(store: RAGStore, docs_dir: Path) -> None:
    if not docs_dir.exists():
        return
    for path in sorted(docs_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            try:
                store.add_document(None, path.name, path.read_bytes(), is_default=True)
            except DocumentParseError:
                continue


def create_app(
    store: RAGStore | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    state: dict[str, object] = {
        "store": store,
        "llm": llm_client
        or LLMClient(
            provider=cfg.llm_provider,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
        ),
    }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["store"] is None:
            embedder = SentenceTransformerEmbedder(cfg.embedding_model)
            rag_store = RAGStore(
                embedder=embedder,
                similarity_threshold=cfg.similarity_threshold,
                top_k=cfg.top_k,
                max_history_turns=cfg.max_history_turns,
                session_ttl_seconds=cfg.session_ttl_seconds,
            )
            _load_default_docs(rag_store, cfg.default_docs_dir)
            state["store"] = rag_store
        yield

    application = FastAPI(title="Chatbot Transformer RAG", lifespan=lifespan)

    def _get_store() -> RAGStore:
        current = state["store"]
        if current is None:
            raise HTTPException(status_code=503, detail="RAG engine belum siap.")
        return current  # type: ignore[return-value]

    def _get_llm() -> LLMClient:
        return state["llm"]  # type: ignore[return-value]

    @application.get("/api/health")
    def health() -> dict[str, object]:
        llm = _get_llm()
        return {
            "status": "ok",
            "llm_configured": llm.is_configured(),
            "llm_provider": llm.provider,
            "llm_model": llm.model,
            "embedding_model": cfg.embedding_model,
        }

    @application.get("/api/documents")
    def list_documents(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> list[dict[str, object]]:
        docs = _get_store().list_documents(x_session_id)
        return [asdict(d) for d in docs]

    @application.post("/api/documents/upload")
    async def upload_documents(
        files: list[UploadFile] = File(...),
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, object]:
        rag_store = _get_store()
        max_bytes = cfg.max_upload_mb * 1024 * 1024
        uploaded = []

        for file in files:
            filename = file.filename or "dokumen"
            content = await file.read()
            if len(content) > max_bytes:
                raise HTTPException(
                    status_code=400,
                    detail=f"Ukuran file '{filename}' melebihi batas maksimal {cfg.max_upload_mb} MB.",
                )
            try:
                info = rag_store.add_document(x_session_id, filename, content, is_default=False)
                uploaded.append(asdict(info))
            except DocumentParseError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"uploaded": uploaded}

    @application.delete("/api/documents/{doc_id}")
    def delete_document(
        doc_id: str,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, bool]:
        try:
            deleted = _get_store().delete_document(x_session_id, doc_id)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if not deleted:
            raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")
        return {"deleted": True}

    @application.post("/api/chat", response_model=ChatResponse)
    async def chat(
        payload: ChatRequest,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> ChatResponse:
        question = payload.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong.")

        rag_store = _get_store()
        llm = _get_llm()
        history = rag_store.get_history(x_session_id)
        rewritten = await llm.rewrite_query(question, history)
        chunks = rag_store.search(x_session_id, rewritten)

        if not chunks:
            fallback = (
                "Maaf, informasi yang relevan tidak ditemukan di dokumen yang tersedia saat ini. "
                "Coba ajukan pertanyaan lain atau unggah dokumen yang membahas topik tersebut."
            )
            return ChatResponse(answer=fallback, rewritten_query=rewritten, sources=[])

        try:
            answer = await llm.generate_answer(question, chunks, history)
        except LLMConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        rag_store.append_history(x_session_id, "user", question)
        rag_store.append_history(x_session_id, "assistant", answer)

        return ChatResponse(
            answer=answer,
            rewritten_query=rewritten,
            sources=[SourceItem(**asdict(c)) for c in chunks],
        )

    @application.post("/api/chat/reset")
    def reset_chat(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, bool]:
        _get_store().reset_history(x_session_id)
        return {"reset": True}

    if STATIC_DIR.exists():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


app = create_app()
