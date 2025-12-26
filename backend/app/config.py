from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Database
    database_url: str = "postgresql+asyncpg://rag_user:rag_password@localhost:5432/rag_db"

    # Mistral AI
    mistral_api_key: str
    mistral_embed_model: str = "mistral-embed"
    mistral_chat_model: str = "mistral-large-latest"

    # Chunking - Hierarchical Parent-Child Strategy
    # Parent chunks: Large context windows for LLM generation
    parent_chunk_size: int = 800
    # Child chunks: Small precise chunks for retrieval/indexing
    # Should be ~4-5x smaller than parent for many-to-one relationship
    child_chunk_size: int = 150
    chunk_overlap: int = 50
    min_chunk_size: int = 50
    # Legacy (for backward compatibility)
    chunk_size: int = 800

    # Retrieval
    top_k_semantic: int = 10
    top_k_keyword: int = 10
    top_k_rerank: int = 5

    # Upload
    max_file_size_mb: int = 50
    allowed_extensions: set[str] = {".pdf"}
    upload_dir: str = "uploads"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    return Settings()
