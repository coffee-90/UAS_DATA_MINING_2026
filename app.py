"""Root entrypoint for running the RAG Chatbot web dashboard."""

import uvicorn

from app.main import app, create_app

__all__ = ["app", "create_app"]


if __name__ == "__main__":
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
