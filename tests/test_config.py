from slu_hpc_rag.config import get_settings


def test_defaults_are_safe():
    s = get_settings()
    assert s.temperature is None  # Claude rejects non-default values
    assert s.cors_origins == []
    assert s.chat_model == "anthropic:claude-sonnet-5-5"
    assert s.llm_base_url == "" and s.llm_api_key == ""
    # The embedding model is not decided yet.
    assert s.embedding_model == "" and s.embedding_base_url == "" and s.embedding_api_key == ""
    assert s.embedding_dimensions == 1024  # matches the chunks.embedding column


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "anthropic:claude-haiku-4-5")
    assert get_settings().chat_model == "anthropic:claude-haiku-4-5"


def test_deployment_settings_from_env(monkeypatch):
    monkeypatch.setenv("CHAT_MODEL", "openai:served-model")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8001/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "embedder")  # a plain name, no "openai:" prefix
    monkeypatch.setenv("EMBEDDING_BASE_URL", "http://localhost:8002/v1")
    monkeypatch.setenv("EMBEDDING_DIMENSIONS", "768")
    s = get_settings()
    assert (s.chat_model, s.llm_base_url) == ("openai:served-model", "http://localhost:8001/v1")
    assert (s.embedding_model, s.embedding_base_url) == (
        "embedder",
        "http://localhost:8002/v1",
    )
    assert s.embedding_dimensions == 768
