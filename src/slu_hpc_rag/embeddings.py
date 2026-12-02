"""Turn text into vectors through an OpenAI-compatible embeddings API.

The model is a setting, not code: EMBEDDING_MODEL is the name the server
knows it by, at EMBEDDING_BASE_URL (vLLM, a LiteLLM proxy, or any other
OpenAI-compatible server). The URL is required: an empty one would make the
client fall back to OpenAI's API, and the docs must not go there. Every reply
is checked against EMBEDDING_DIMENSIONS, because a server that ignores the
``dimensions`` parameter returns the model's full size and those vectors must
never reach the database.

``embed`` is for documents, which are embedded as they are. ``embed_query``
is for search queries: some models (e.g. Qwen3-Embedding) want an instruction
in front of queries only, set with EMBEDDING_QUERY_PREFIX.
"""

import math
from collections.abc import Sequence
from typing import Any

from openai import OpenAI, OpenAIError

from slu_hpc_rag.config import Settings, get_settings

BATCH_SIZE = 64  # texts per request


class EmbeddingError(RuntimeError):
    """Embeddings could not be made, or the server's reply can't be stored."""


def embed(
    texts: Sequence[str], *, settings: Settings | None = None, client: Any = None
) -> list[list[float]]:
    """One vector per text, in the same order, each EMBEDDING_DIMENSIONS long."""
    settings = settings or get_settings()
    if not settings.embedding_model:
        raise EmbeddingError("EMBEDDING_MODEL is not set; see .env.example.")
    if not texts:
        return []
    client = client or make_client(settings)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = list(texts[start : start + BATCH_SIZE])
        try:
            reply = client.embeddings.create(
                model=settings.embedding_model,
                input=batch,
                dimensions=settings.embedding_dimensions,
                encoding_format="float",
            )
        except OpenAIError as err:
            raise EmbeddingError(f"embedding request failed: {err}") from err
        vectors += _checked(reply.data, len(batch), settings.embedding_dimensions, start)
    return vectors


def embed_query(
    query: str, *, settings: Settings | None = None, client: Any = None
) -> list[float]:
    """The vector for a search query, with EMBEDDING_QUERY_PREFIX in front."""
    settings = settings or get_settings()
    return embed([settings.embedding_query_prefix + query], settings=settings, client=client)[0]


def make_client(settings: Settings) -> OpenAI:
    """Client for the configured server; the key is passed explicitly since .env isn't exported."""
    if not settings.embedding_base_url:
        raise EmbeddingError("EMBEDDING_BASE_URL is not set; see .env.example.")
    # The client refuses to start without a key; a local server ignores it.
    api_key = settings.embedding_api_key or "not-needed"
    return OpenAI(base_url=settings.embedding_base_url, api_key=api_key)


def _checked(
    items: Sequence[Any], expected: int, dimensions: int, offset: int
) -> list[list[float]]:
    """The batch's vectors in input order, after checking the reply can be stored."""
    items = sorted(items, key=lambda item: item.index)  # the API doesn't promise order
    if [item.index for item in items] != list(range(expected)):
        raise EmbeddingError(
            f"expected {expected} embeddings for texts {offset}-{offset + expected - 1}, "
            f"got indices {[item.index for item in items]}"
        )
    vectors = []
    for item in items:
        vector = item.embedding
        if len(vector) != dimensions:
            raise EmbeddingError(
                f"embedding for text {offset + item.index} has {len(vector)} dimensions, "
                f"expected EMBEDDING_DIMENSIONS={dimensions}. The server may have ignored "
                "the dimensions parameter, or the model doesn't support that size."
            )
        if not all(
            isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)
            for x in vector
        ):
            raise EmbeddingError(f"embedding for text {offset + item.index} has non-numbers")
        vectors.append([float(x) for x in vector])
    return vectors
