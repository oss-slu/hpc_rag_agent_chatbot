import json

import httpx2
import pytest
from conftest import FakeEmbeddingClient, fake_vector
from openai import OpenAI

from slu_hpc_rag import embeddings
from slu_hpc_rag.config import Settings
from slu_hpc_rag.embeddings import EmbeddingError, embed, embed_query, make_client

SETTINGS = Settings(embedding_model="fake-embedder")
TEXTS = [f"chunk {i}" for i in range(7)]


def test_batches_and_keeps_input_order(monkeypatch):
    monkeypatch.setattr(embeddings, "BATCH_SIZE", 3)
    client = FakeEmbeddingClient()  # replies in reverse order
    assert embed(TEXTS, settings=SETTINGS, client=client) == [fake_vector(t, 1024) for t in TEXTS]
    assert [call["input"] for call in client.calls] == [TEXTS[0:3], TEXTS[3:6], TEXTS[6:]]


def test_always_asks_for_the_configured_size():
    client = FakeEmbeddingClient()
    settings = Settings(embedding_model="m", embedding_dimensions=256)
    assert len(embed(["a"], settings=settings, client=client)[0]) == 256
    assert client.calls == [
        {"model": "m", "input": ["a"], "dimensions": 256, "encoding_format": "float"}
    ]


def test_rejects_vectors_of_the_wrong_size():
    # e.g. a proxy that drops `dimensions`, so the model sends its full size
    message = "2560 dimensions, expected EMBEDDING_DIMENSIONS=1024"
    with pytest.raises(EmbeddingError, match=message):
        embed(TEXTS, settings=SETTINGS, client=FakeEmbeddingClient(1, wrong_size=2560))


def test_needs_a_model():
    client = FakeEmbeddingClient()
    with pytest.raises(EmbeddingError, match="EMBEDDING_MODEL is not set"):
        embed(TEXTS, settings=Settings(), client=client)
    assert client.calls == []


def test_no_texts_no_request():
    client = FakeEmbeddingClient()
    assert embed([], settings=SETTINGS, client=client) == []
    assert client.calls == []


def test_server_errors_are_reported():
    with pytest.raises(EmbeddingError, match="went away"):
        embed(TEXTS, settings=SETTINGS, client=FakeEmbeddingClient(bad_call=1))


class OneReply:
    def __init__(self, *items):
        self.embeddings = self
        self.items = items

    def create(self, **kwargs):
        from types import SimpleNamespace

        return SimpleNamespace(data=[SimpleNamespace(index=i, embedding=e) for i, e in self.items])


@pytest.mark.parametrize(
    "client, message",
    [
        (OneReply((0, [0.5] * 1024)), "expected 2 embeddings"),  # one missing
        (OneReply((0, [0.5] * 1024), (0, [0.5] * 1024)), "got indices"),
        (OneReply((0, [0.5] * 1024), (1, [float("nan")] * 1024)), "non-numbers"),
        (OneReply((0, [0.5] * 1024), (1, ["0.5"] * 1024)), "non-numbers"),
    ],
)
def test_rejects_replies_that_cannot_be_stored(client, message):
    with pytest.raises(EmbeddingError, match=message):
        embed(["a", "b"], settings=SETTINGS, client=client)


def test_real_client_sends_an_openai_style_request():
    seen = []

    def server(request):
        body = json.loads(request.content)
        seen.append((str(request.url), request.headers["authorization"], body))
        data = [
            {"object": "embedding", "index": i, "embedding": fake_vector(t, body["dimensions"])}
            for i, t in enumerate(body["input"])
        ]
        return httpx2.Response(200, json={"object": "list", "data": data, "model": body["model"]})

    client = OpenAI(
        base_url="http://localhost:8002/v1",
        api_key="local-key",
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )
    assert embed(["a", "b"], settings=SETTINGS, client=client) == [
        fake_vector("a", 1024),
        fake_vector("b", 1024),
    ]
    url, auth, body = seen[0]
    assert url == "http://localhost:8002/v1/embeddings"
    assert auth == "Bearer local-key"
    assert body == {
        "model": "fake-embedder",
        "input": ["a", "b"],
        "dimensions": 1024,
        "encoding_format": "float",
    }


def test_query_prefix_goes_on_queries_only():
    prefix = "Instruct: Find documentation that answers the question\nQuery: "
    settings = Settings(embedding_model="m", embedding_query_prefix=prefix)
    client = FakeEmbeddingClient()
    assert embed_query("How do I submit?", settings=settings, client=client) == fake_vector(
        prefix + "How do I submit?", 1024
    )
    embed(["A document."], settings=settings, client=client)
    assert [call["input"] for call in client.calls] == [
        [prefix + "How do I submit?"],
        ["A document."],
    ]


def test_query_without_prefix_and_with_a_bad_size():
    client = FakeEmbeddingClient()
    assert embed_query("q", settings=SETTINGS, client=client) == fake_vector("q", 1024)
    with pytest.raises(EmbeddingError, match="2560 dimensions"):
        embed_query("q", settings=SETTINGS, client=FakeEmbeddingClient(1, wrong_size=2560))


def test_query_prefix_with_a_newline_can_be_set_in_dotenv(tmp_path):
    env = tmp_path / ".env"
    env.write_text('EMBEDDING_QUERY_PREFIX="Instruct: Find docs\\nQuery: "\n')
    assert Settings(_env_file=env).embedding_query_prefix == "Instruct: Find docs\nQuery: "


def test_client_uses_the_embedding_settings():
    settings = Settings(embedding_base_url="http://localhost:8002/v1", embedding_api_key="k")
    client = make_client(settings)
    assert str(client.base_url) == "http://localhost:8002/v1/"
    assert client.api_key == "k"


def test_local_server_needs_no_key():
    client = make_client(Settings(embedding_base_url="http://localhost:8002/v1"))
    assert client.api_key == "not-needed"


@pytest.mark.parametrize("openai_key_in_env", [True, False], ids=["env-key", "no-key"])
def test_needs_a_server_url(monkeypatch, openai_key_in_env):
    # Without a URL the OpenAI client would fall back to api.openai.com and
    # send every chunk of the docs there.
    if openai_key_in_env:
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-openai-key")
    created = []
    monkeypatch.setattr(embeddings, "OpenAI", lambda **kwargs: created.append(kwargs))
    with pytest.raises(EmbeddingError, match="EMBEDDING_BASE_URL is not set"):
        embed(TEXTS, settings=SETTINGS)
    with pytest.raises(EmbeddingError, match="EMBEDDING_BASE_URL is not set"):
        make_client(Settings(embedding_api_key="k"))
    assert created == []
