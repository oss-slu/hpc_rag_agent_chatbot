"""Runtime settings, read from environment variables or a local .env file."""

from functools import cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://hpc:hpc@localhost:5432/hpc_rag"
    # "openai:<model>" for an OpenAI-compatible server at LLM_BASE_URL (like the
    # dev gateway), or an anthropic: model.
    chat_model: str = "anthropic:claude-sonnet-5-5"
    # Empty for Claude; required for openai: models (the OpenAI-compatible endpoint).
    llm_base_url: str = ""
    # Key for an OpenAI-compatible endpoint that needs one. Claude uses ANTHROPIC_API_KEY.
    llm_api_key: str = ""
    # Unset: the provider default. Claude Sonnet 5.5 and newer reject any other
    # value; set it only for models that accept it.
    temperature: float | None = None
    anthropic_api_key: str | None = None
    # The embedding model is not decided yet, so these are empty by default.
    # The name the server knows the model by, e.g. "embed" (no "openai:" prefix).
    embedding_model: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    # Put in front of search queries only (never documents), for models that
    # want an instruction there, e.g. Qwen3-Embedding: "Instruct: <task>\nQuery: ".
    embedding_query_prefix: str = ""
    # Must match the chunks.embedding vector column.
    embedding_dimensions: int = 1024
    cors_origins: list[str] = []


@cache
def get_settings() -> Settings:
    return Settings()
