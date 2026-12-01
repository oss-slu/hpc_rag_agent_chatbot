import hashlib
import json
import os
import re
from dataclasses import replace
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.messages.tool import tool_call_chunk
from langchain_core.outputs import ChatGenerationChunk
from openai import OpenAIError

from slu_hpc_rag.answers import AnswerRecord, Rating
from slu_hpc_rag.config import Settings, get_settings

# Settings that a developer's shell may export.
SETTINGS_ENV = (
    "DATABASE_URL",
    "CHAT_MODEL",
    "LLM_BASE_URL",
    "LLM_API_KEY",
    "CORS_ORIGINS",
    "TEMPERATURE",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "EMBEDDING_MODEL",
    "EMBEDDING_BASE_URL",
    "EMBEDDING_API_KEY",
    "EMBEDDING_QUERY_PREFIX",
    "EMBEDDING_DIMENSIONS",
)

# Tests never read a developer's .env or exported settings. Done at import so
# module-level Settings() in test files (built before any fixture runs) are
# isolated too.
Settings.model_config["env_file"] = None
for _var in SETTINGS_ENV:
    os.environ.pop(_var, None)


class MemoryAnswerStore:
    """In-memory AnswerStore for tests that don't need a database."""

    def __init__(self) -> None:
        self.answers: dict[UUID, AnswerRecord] = {}
        self.ratings: dict[UUID, tuple[Rating, str | None]] = {}

    async def save(self, record: AnswerRecord) -> UUID:
        answer_id = uuid4()
        self.answers[answer_id] = replace(record)
        return answer_id

    async def rate(self, answer_id: UUID, rating: Rating, comment: str | None = None) -> bool:
        if answer_id not in self.answers:
            return False
        self.ratings[answer_id] = (rating, comment)
        return True


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def database_url():
    """A freshly emptied test database; skips the test if none is configured."""
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.skip("TEST_DATABASE_URL not set")
    import psycopg

    with psycopg.connect(url, autocommit=True) as conn:
        conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    return url


def fake_vector(text: str, dimensions: int) -> list[float]:
    """A made-up embedding that depends only on the text (exact in float4, so it round-trips)."""
    digest = hashlib.sha256(text.encode()).digest()
    return [(digest[i % len(digest)] + 1) / 256 for i in range(dimensions)]


class FakeEmbeddingClient:
    """Offline stand-in for ``openai.OpenAI`` that answers embeddings requests.

    Replies come back in reverse order (the API doesn't promise order). From
    request number ``bad_call`` on, it either fails or (with ``wrong_size``)
    ignores ``dimensions``, as a proxy that drops the parameter would.
    """

    def __init__(self, bad_call: int | None = None, wrong_size: int | None = None) -> None:
        self.embeddings = self
        self.calls: list[dict] = []
        self.bad_call = bad_call
        self.wrong_size = wrong_size

    def create(self, *, model, input, dimensions, encoding_format):
        self.calls.append(
            {
                "model": model,
                "input": list(input),
                "dimensions": dimensions,
                "encoding_format": encoding_format,
            }
        )
        size = dimensions
        if self.bad_call is not None and len(self.calls) >= self.bad_call:
            if not self.wrong_size:
                raise OpenAIError("the embedding server went away")
            size = self.wrong_size
        data = [
            SimpleNamespace(index=i, embedding=fake_vector(text, size))
            for i, text in enumerate(input)
        ]
        return SimpleNamespace(data=data[::-1])


def fake_embed(texts) -> list[list[float]]:
    return [fake_vector(text, 1024) for text in texts]


class ScriptedModel(GenericFakeChatModel):
    """Offline stand-in for a chat model that replies from a fixed script.

    Streams like the real providers: string content word by word (vLLM),
    list content one block at a time (Claude), then any tool calls. Records
    the ``tool_choice`` each model call was bound with.
    """

    tool_choices: list = []

    def bind_tools(self, tools, tool_choice=None, **kwargs):
        self.tool_choices.append(tool_choice)
        return self

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        reply = self._generate(messages, stop=stop, **kwargs).generations[0].message
        if isinstance(reply.content, str):
            pieces = [p for p in re.split(r"(\s)", reply.content) if p]
        else:
            pieces = [[block] for block in reply.content]
        for piece in pieces:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece, id=reply.id))
        if reply.tool_calls:
            calls = [
                tool_call_chunk(name=c["name"], args=json.dumps(c["args"]), id=c["id"], index=i)
                for i, c in enumerate(reply.tool_calls)
            ]
            yield ChatGenerationChunk(
                message=AIMessageChunk(content="", id=reply.id, tool_call_chunks=calls)
            )


def calls_tool(name: str, **args) -> AIMessage:
    """A scripted reply that calls a tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


@pytest.fixture
def scripted_model():
    def make(*replies: str | AIMessage) -> ScriptedModel:
        script = (r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies)
        return ScriptedModel(messages=iter(script))

    return make


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Keep tests independent of a developer's real .env and environment."""
    monkeypatch.chdir("/")
    for var in SETTINGS_ENV:  # in case a test or import set one
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()
