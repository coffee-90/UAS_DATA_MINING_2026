from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Application configuration loaded from environment variables."""

    llm_provider: str
    llm_api_key: str = field(repr=False)
    llm_model: str
    embedding_model: str
    max_upload_mb: int
    similarity_threshold: float
    top_k: int
    max_history_turns: int
    session_ttl_seconds: int
    default_docs_dir: Path
    index_dir: Path
    evaluation_dir: Path


def get_settings() -> Settings:
    """Load .env (if present) and return typed application settings."""
    load_dotenv(BASE_DIR / ".env")
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    default_model = "gemini-3.5-flash-lite" if provider == "gemini" else "llama-3.3-70b-versatile"
    return Settings(
        llm_provider=provider,
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", default_model).strip() or default_model,
        embedding_model=os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2").strip(),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "10")),
        similarity_threshold=float(os.getenv("SIMILARITY_THRESHOLD", "0.45")),
        top_k=int(os.getenv("TOP_K", "4")),
        max_history_turns=int(os.getenv("MAX_HISTORY_TURNS", "6")),
        session_ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "3600")),
        default_docs_dir=BASE_DIR / "data" / "default_docs",
        index_dir=BASE_DIR / "data" / "index",
        evaluation_dir=BASE_DIR / "evaluation",
    )
