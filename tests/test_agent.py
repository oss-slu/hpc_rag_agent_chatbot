import pytest
from conftest import calls_tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from slu_hpc_rag import agent
from slu_hpc_rag.agent import (
    SYSTEM_PROMPT,
    answer_text,
    build_agent,
    build_model,
    first_tool_call_only,
)
from slu_hpc_rag.config import Settings, get_settings
from slu_hpc_rag.contracts import Chunk
from slu_hpc_rag.tools import search_docs as docs_tool

STUB = Chunk(
    url="https://example.edu/batch/",
    title="Batch jobs",
    heading="",
    source="libra",
    body="Submit with sbatch.",
    score=0.5,
)


@pytest.fixture
def asked(monkeypatch) -> list[str]:
    """Queries sent to a stub search that always finds STUB."""
    queries: list[str] = []
    monkeypatch.setattr(docs_tool, "search", lambda q: queries.append(q) or [STUB])
    return queries


def ask(agent, question: str, history=()) -> dict:
    return agent.invoke({"messages": [*history, HumanMessage(question)]})


def test_first_model_call_of_each_question_must_search(scripted_model, asked):
    search = [calls_tool("search_docs", query="q") for _ in range(2)]
    model = scripted_model(search[0], "First answer.", search[1], "Second answer.")
    agent = build_agent(model, [docs_tool.search_docs])
    first = ask(agent, "first question")
    assert model.tool_choices == ["search_docs", None]
    ask(agent, "second question", first["messages"])
    assert model.tool_choices == ["search_docs", None, "search_docs", None]


def test_search_is_only_forced_when_search_docs_is_registered(scripted_model):
    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return "found"

    model = scripted_model("Done.")
    ask(build_agent(model, [lookup]), "q")
    assert model.tool_choices == [None]


def test_agent_answers_with_offline_model(scripted_model):
    agent = build_agent(scripted_model("Use sbatch to submit jobs."))
    result = agent.invoke({"messages": [{"role": "user", "content": "How do I submit?"}]})
    assert answer_text(result) == "Use sbatch to submit jobs."


def use(call_id: str, query: str) -> dict:
    return {"type": "tool_use", "id": call_id, "name": "lookup", "input": {"query": query}}


def test_only_the_first_tool_call_is_kept_with_the_text():
    message = AIMessage(
        content=[{"type": "text", "text": "Let me look."}, use("c1", "a"), use("c2", "b")],
        tool_calls=[
            {"name": "lookup", "args": {"query": "a"}, "id": "c1"},
            {"name": "other", "args": {}, "id": "c2"},
        ],
        invalid_tool_calls=[{"name": "lookup", "args": "{", "id": "c3", "error": None}],
    )
    trimmed = first_tool_call_only(message)
    assert [c["id"] for c in trimmed.tool_calls] == ["c1"]
    assert trimmed.invalid_tool_calls == []
    # Claude's dropped tool_use blocks would otherwise be sent back unanswered.
    assert trimmed.content == [{"type": "text", "text": "Let me look."}, use("c1", "a")]


def test_duplicate_tool_use_ids_keep_one_block():
    calls = [{"name": "lookup", "args": {"query": q}, "id": "same"} for q in "ab"]
    message = AIMessage(content=[use("same", "a"), use("same", "b")], tool_calls=calls)
    trimmed = first_tool_call_only(message)
    assert trimmed.content == [use("same", "a")]
    assert [c["args"] for c in trimmed.tool_calls] == [{"query": "a"}]


@pytest.mark.parametrize(
    "message",
    [AIMessage(content="Done."), calls_tool("lookup", query="a")],
    ids=["no-calls", "one-call"],
)
def test_turns_with_at_most_one_call_are_left_alone(message):
    assert first_tool_call_only(message) is message


def test_agent_runs_one_tool_call_per_turn(scripted_model):
    ran = []

    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        ran.append(query)
        return "found"

    two = AIMessage(
        content="",
        tool_calls=[{"name": "lookup", "args": {"query": q}, "id": q} for q in ("a", "b")],
    )
    agent = build_agent(scripted_model(two, "Done."), [lookup])
    result = agent.invoke({"messages": [{"role": "user", "content": "q"}]})
    assert ran == ["a"]
    assert [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)] == ["a"]
    assert answer_text(result) == "Done."


def test_system_prompt_demands_citations_and_honesty():
    assert "Cite" in SYSTEM_PROMPT
    assert "Research Computing" in SYSTEM_PROMPT
    assert "Don't write a Sources list" in SYSTEM_PROMPT  # the API lists the cited pages


def test_answer_text_handles_content_blocks():
    msg = AIMessage(content=[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])
    assert answer_text({"messages": [msg]}) == "ab"


def test_build_model_uses_configured_model():
    model = build_model(Settings(chat_model="anthropic:claude-haiku-4-5", anthropic_api_key="x"))
    assert "haiku" in model.model
    assert model.temperature is None  # not sent; Claude Sonnet 5.5+ returns 400 for it
    assert model.anthropic_api_key.get_secret_value() == "x"  # key from .env is used


def test_build_model_sends_temperature_only_when_set():
    settings = Settings(
        chat_model="anthropic:claude-haiku-4-5", anthropic_api_key="x", temperature=0.2
    )
    assert build_model(settings).temperature == 0.2


def test_build_model_uses_anthropic_endpoint_without_base_url():
    settings = Settings(chat_model="anthropic:claude-haiku-4-5", llm_api_key="not-for-claude")
    model = build_model(settings)
    assert model.anthropic_api_url == "https://api.anthropic.com"
    assert model.anthropic_api_key.get_secret_value() != "not-for-claude"


def test_build_model_points_openai_models_at_llm_base_url():
    settings = Settings(
        chat_model="openai:served-model",
        llm_base_url="http://localhost:8001/v1",
        llm_api_key="local-key",
        temperature=0,
    )
    model = build_model(settings)
    assert model.model_name == "served-model"
    assert model.openai_api_base == "http://localhost:8001/v1"
    assert model.openai_api_key.get_secret_value() == "local-key"
    assert model.temperature == 0


@pytest.fixture
def constructed(monkeypatch):
    """Records every chat model build_model tries to create."""
    calls = []
    monkeypatch.setattr(agent, "init_chat_model", lambda *a, **kw: calls.append((a, kw)))
    return calls


def test_claude_with_llm_base_url_is_refused(constructed):
    # The Anthropic client would send the Anthropic key to that server.
    settings = Settings(
        chat_model="anthropic:claude-haiku-4-5",
        llm_base_url="http://localhost:8001/v1",
        anthropic_api_key="synthetic-anthropic-key",
        llm_api_key="synthetic-local-key",
    )
    with pytest.raises(ValueError, match="LLM_BASE_URL is only for openai: models"):
        build_model(settings)
    assert constructed == []


@pytest.mark.parametrize("anthropic_key_in_env", [True, False], ids=["env-key", "no-key"])
def test_claude_with_llm_base_url_from_env_is_refused(
    monkeypatch, constructed, anthropic_key_in_env
):
    if anthropic_key_in_env:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-anthropic-key")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8001/v1")
    with pytest.raises(ValueError, match="unset it to use Claude"):
        build_model(get_settings())
    assert constructed == []


@pytest.mark.parametrize("openai_key_in_env", [True, False], ids=["env-key", "no-key"])
def test_openai_model_without_llm_base_url_is_refused(monkeypatch, constructed, openai_key_in_env):
    # Without a URL the OpenAI client would fall back to api.openai.com.
    if openai_key_in_env:
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key")
    monkeypatch.setenv("CHAT_MODEL", "openai:chat")
    with pytest.raises(ValueError, match="Set LLM_BASE_URL for openai: models"):
        build_model(get_settings())
    assert constructed == []


def test_build_model_needs_no_key_for_a_local_server():
    settings = Settings(chat_model="openai:served-model", llm_base_url="http://localhost:8001/v1")
    model = build_model(settings)
    assert model.openai_api_base == "http://localhost:8001/v1"
    assert model.temperature is None  # still only sent when configured
