from contextlib import asynccontextmanager
from dataclasses import asdict
import json
from pathlib import Path
from typing import Annotated, Literal
import uuid

from fastapi import FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.llm import LLMClient, LLMConfigError, LLMRequestError
from app.parsers import CHUNKING_STRATEGIES, DocumentParseError
from app.rag import RAGStore, SentenceTransformerEmbedder

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
StrategyName = Literal["fixed", "recursive"]
RetrievalMode = Literal["dense", "hybrid"]


class ChatRequest(BaseModel):
    question: str
    chunking_strategy: StrategyName = "recursive"
    retrieval_mode: RetrievalMode = "hybrid"


class SourceItem(BaseModel):
    filename: str
    chunk_index: int
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    text: str
    is_default: bool


class ChatResponse(BaseModel):
    answer: str
    rewritten_query: str
    chunking_strategy: StrategyName = "recursive"
    retrieval_mode: RetrievalMode = "hybrid"
    sources: list[SourceItem]


def create_app(
    store: RAGStore | None = None,
    llm_client: LLMClient | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    initial_stores: dict[str, RAGStore] | None = (
        {s: store for s in CHUNKING_STRATEGIES} if store is not None else None
    )
    state: dict[str, object] = {
        "stores": initial_stores,
        "llm": llm_client
        or LLMClient(
            provider=cfg.llm_provider,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
        ),
    }

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if state["stores"] is None:
            embedder = SentenceTransformerEmbedder(cfg.embedding_model)
            built: dict[str, RAGStore] = {}
            for strategy in CHUNKING_STRATEGIES:
                rag_store = RAGStore(
                    embedder=embedder,
                    similarity_threshold=cfg.similarity_threshold,
                    top_k=cfg.top_k,
                    max_history_turns=cfg.max_history_turns,
                    session_ttl_seconds=cfg.session_ttl_seconds,
                    chunking_strategy=strategy,
                    index_dir=cfg.index_dir,
                )
                rag_store.load_or_build_default_docs(cfg.default_docs_dir)
                built[strategy] = rag_store
            state["stores"] = built
        yield

    application = FastAPI(title="Chatbot Transformer RAG", lifespan=lifespan)

    def _get_stores() -> dict[str, RAGStore]:
        current = state["stores"]
        if current is None:
            raise HTTPException(status_code=503, detail="RAG engine belum siap.")
        return current  # type: ignore[return-value]

    def _get_store(strategy: str = "recursive") -> RAGStore:
        stores = _get_stores()
        return stores.get(strategy) or next(iter(stores.values()))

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
            "vector_db": "FAISS (IndexFlatIP)",
        }

    @application.get("/api/stats")
    def get_stats(
        strategy: StrategyName = Query(default="recursive"),
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, object]:
        stores = _get_stores()
        active = _get_store(strategy)
        base = active.get_stats(x_session_id)
        per_strategy = {
            name: {
                "chunk_count": st.get_stats(x_session_id)["chunk_count"],
                "document_count": st.get_stats(x_session_id)["document_count"],
            }
            for name, st in stores.items()
        }
        return {**base, "strategies": per_strategy}

    @application.get("/api/evaluation")
    def get_evaluation() -> dict[str, object]:
        summary_file = cfg.evaluation_dir / "summary.json"
        if not summary_file.exists():
            return {"available": False}
        try:
            data = json.loads(summary_file.read_text(encoding="utf-8"))
            return {"available": True, **data}
        except Exception:
            return {"available": False}

    @application.get("/api/documents")
    def list_documents(
        strategy: StrategyName = Query(default="recursive"),
        x_session_id: Annotated[str, Header()] = "default",
    ) -> list[dict[str, object]]:
        docs = _get_store(strategy).list_documents(x_session_id)
        return [asdict(d) for d in docs]

    @application.post("/api/documents/upload")
    async def upload_documents(
        files: list[UploadFile] = File(...),
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, object]:
        stores = _get_stores()
        unique_stores = list({id(st): st for st in stores.values()}.values())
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
            shared_doc_id = uuid.uuid4().hex[:12]
            first_info = None
            try:
                for st in unique_stores:
                    info = st.add_document(
                        x_session_id,
                        filename,
                        content,
                        is_default=False,
                        doc_id=shared_doc_id,
                    )
                    if first_info is None:
                        first_info = info
                if first_info is not None:
                    uploaded.append(asdict(first_info))
            except DocumentParseError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return {"uploaded": uploaded}

    @application.delete("/api/documents/{doc_id}")
    def delete_document(
        doc_id: str,
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, bool]:
        stores = _get_stores()
        unique_stores = list({id(st): st for st in stores.values()}.values())
        deleted_any = False
        try:
            for st in unique_stores:
                if st.delete_document(x_session_id, doc_id):
                    deleted_any = True
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

        if not deleted_any:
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

        rag_store = _get_store(payload.chunking_strategy)
        history_store = _get_store("recursive")
        llm = _get_llm()
        history = history_store.get_history(x_session_id)
        rewritten = await llm.rewrite_query(question, history)
        chunks = rag_store.search(x_session_id, rewritten, mode=payload.retrieval_mode)

        if not chunks:
            fallback = (
                "Maaf, informasi yang relevan tidak ditemukan di dokumen yang tersedia saat ini. "
                "Coba ajukan pertanyaan lain atau unggah dokumen yang membahas topik tersebut."
            )
            return ChatResponse(
                answer=fallback,
                rewritten_query=rewritten,
                chunking_strategy=payload.chunking_strategy,
                retrieval_mode=payload.retrieval_mode,
                sources=[],
            )

        try:
            answer = await llm.generate_answer(question, chunks, history)
        except LLMConfigError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMRequestError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        history_store.append_history(x_session_id, "user", question)
        history_store.append_history(x_session_id, "assistant", answer)

        return ChatResponse(
            answer=answer,
            rewritten_query=rewritten,
            chunking_strategy=payload.chunking_strategy,
            retrieval_mode=payload.retrieval_mode,
            sources=[SourceItem(**asdict(c)) for c in chunks],
        )

    @application.post("/api/chat/reset")
    def reset_chat(
        x_session_id: Annotated[str, Header()] = "default",
    ) -> dict[str, bool]:
        for st in _get_stores().values():
            st.reset_history(x_session_id)
        return {"reset": True}

    if STATIC_DIR.exists():
        application.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")

    return application


app = create_app()
