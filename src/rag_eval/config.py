import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    ollama_url: str = os.getenv("RAG_OLLAMA_URL", "http://localhost:11434")
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
    chat_model: str = os.getenv("RAG_CHAT_MODEL", "qwen2.5:7b-instruct")
    qdrant_url: str = os.getenv("RAG_QDRANT_URL", "http://localhost:6333")
    collection: str = os.getenv("RAG_COLLECTION", "northwind")
    top_k: int = int(os.getenv("RAG_TOP_K", "4"))
    score_floor: float = float(os.getenv("RAG_SCORE_FLOOR", "0.57"))
    chunker: str = os.getenv("RAG_CHUNKER", "recursive")


settings = Settings()
