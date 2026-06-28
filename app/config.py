from pydantic_settings import BaseSettings
from typing import Literal


class Settings(BaseSettings):
    # LLM provider
    llm_provider: Literal["ollama", "openai"] = "ollama"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"

    # OpenAI-compatible fallback
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-3.5-turbo"

    # Embeddings
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # ChromaDB
    chroma_persist_dir: str = "./vector_store"
    chroma_collection: str = "healthcare_docs"

    # Document ingestion
    data_dir: str = "./data"
    chunk_size: int = 500
    chunk_overlap: int = 50

    # SQLite appointments DB
    appointments_db: str = "./appointments.db"

    # JWT
    jwt_secret_key: str = "change-this-in-production-please"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60

    # Logging
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
