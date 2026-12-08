"""Application configuration for AgentMind loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized environment-driven configuration with safe local defaults."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AgentMind"
    env: str = "development"
    data_dir: Path = Field(default=Path("./data"))

    # Storage settings
    storage_mode: Literal["auto", "mongodb", "local"] = "auto"
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db: str = "agentmind"

    # Embedding & NLP settings
    embedding_backend: Literal["auto", "sentence_transformers", "onnx", "hashing"] = "auto"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_dim: int = 384
    spacy_model: str = "en_core_web_sm"

    # Configurable LLM provider (no API key required by default)
    llm_provider: Literal["local_rule", "ollama", "openai_compatible"] = "local_rule"
    llm_model: str = "llama3.2"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 20.0

    # Retrieval & Router thresholds
    context_token_budget: int = 1800
    ambiguity_delta: float = 0.20
    duplicate_similarity_threshold: float = 0.90
    default_decay_half_life_days: float = 45.0
    max_retrieval_retries: int = 1

    # Security & Isolation
    api_keys: str = ""
    require_auth: bool = False
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000"

    def parsed_api_keys(self) -> set[str]:
        """Return configured API keys as a stripped set."""
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    def parsed_cors_origins(self) -> list[str]:
        """Return allowed CORS origins."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
