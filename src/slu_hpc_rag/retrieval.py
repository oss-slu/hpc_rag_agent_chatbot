"""Hybrid search over the documentation index.

One query runs two searches: the 20 chunks nearest the question's embedding
(cosine distance) and the 20 best full-text matches, which catch exact terms
such as flags and partition names. The two rankings are merged with
reciprocal rank fusion, chunks from the cluster's own docs get a small boost,
and the best ``k`` are returned. When nothing matches the words and nothing
is close in meaning, the result is empty rather than a list of poor guesses.

The first search in a process also checks that the index was built with
EMBEDDING_MODEL: vectors from another model of the same size pass every other
check, and search would just quietly get worse.
"""

import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Literal

import psycopg

from slu_hpc_rag import embeddings
from slu_hpc_rag.config import Settings, get_settings
from slu_hpc_rag.contracts import Chunk

POOL = 20  # candidates taken from each search
RRF_K = 60  # score = sum(1 / (RRF_K + rank)) over the searches that found a chunk
LIBRA_BOOST = 1.2  # the cluster's own docs beat the general Slurm manual on a near-tie
MIN_SIMILARITY = 0.3  # with no full-text hits, the nearest chunk must be at least this close

# Text search uses the same 'english' configuration as chunks.body_tsv (0001).
# The nearest-20 subquery can use the HNSW index; on small tables the planner
# may choose a sequential scan instead, which is just as fast there.
_SEARCH = """
WITH vector_hits AS (
    SELECT id, 1 - distance AS similarity, row_number() OVER (ORDER BY distance, id) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s::vector AS distance
        FROM chunks
        ORDER BY embedding <=> %(embedding)s::vector
        LIMIT %(pool)s
    ) AS nearest
),
text_hits AS (
    SELECT id, row_number() OVER (ORDER BY ts_rank_cd(body_tsv, query) DESC, id) AS rank
    FROM chunks, websearch_to_tsquery('english', %(text)s) AS query
    WHERE body_tsv @@ query
    ORDER BY rank
    LIMIT %(pool)s
)
SELECT c.id, c.source_url, coalesce(d.title, d.slug), coalesce(c.heading, ''),
       coalesce(d.source, 'slurm'), c.body, v.rank, v.similarity, t.rank
FROM vector_hits AS v
FULL JOIN text_hits AS t ON t.id = v.id
JOIN chunks AS c ON c.id = coalesce(v.id, t.id)
JOIN documents AS d ON d.slug = c.doc_slug
"""

# websearch_to_tsquery reads "-word" as NOT word, but in questions it is a flag
# (-N, --time, "(-N)"). Every dash that isn't inside a word (mem-per-cpu) goes.
_NOT_IN_WORD_DASH = re.compile(r"(?<!\w)-|-(?!\w)")

QueryEmbedder = Callable[[str], list[float]]

# (DATABASE_URL, EMBEDDING_MODEL) pairs whose index has been checked.
_checked_index_models: set[tuple[str, str]] = set()


@dataclass(frozen=True)
class Hit:
    """A chunk found by one or both searches, with its rank in each (1 = best)."""

    id: int
    url: str
    title: str
    heading: str
    source: Literal["libra", "slurm"]
    body: str
    vector_rank: int | None = None
    similarity: float | None = None  # 1 - cosine distance
    text_rank: int | None = None


def search(
    query: str,
    k: int = 8,
    *,
    settings: Settings | None = None,
    embed_query: QueryEmbedder | None = None,
    conn: psycopg.Connection | None = None,
) -> list[Chunk]:
    """The ``k`` chunks most relevant to ``query``, best first; ``[]`` if nothing is relevant.

    Uses ``embeddings.embed_query`` and a new connection unless given others.
    """
    if not query.strip() or k < 1:
        return []
    settings = settings or get_settings()
    embed_query = embed_query or (lambda text: embeddings.embed_query(text, settings=settings))
    vector = embed_query(query)
    if len(vector) != settings.embedding_dimensions:
        raise embeddings.EmbeddingError(
            f"query embedding has {len(vector)} dimensions, "
            f"expected EMBEDDING_DIMENSIONS={settings.embedding_dimensions}"
        )
    if not all(math.isfinite(x) for x in vector) or not any(vector):
        # Cosine similarity is undefined for these, so nothing could be judged relevant.
        raise embeddings.EmbeddingError("query embedding is all zeros or not finite")
    params = {
        "embedding": "[" + ",".join(repr(float(x)) for x in vector) + "]",
        "text": text_query(query),
        "pool": POOL,
    }
    if conn is None:
        with psycopg.connect(settings.database_url) as new_conn:
            check_index_model(new_conn, settings)
            rows = new_conn.execute(_SEARCH, params).fetchall()
    else:
        check_index_model(conn, settings)
        rows = conn.execute(_SEARCH, params).fetchall()
    return fuse((Hit(*row) for row in rows), k)


def check_index_model(conn: psycopg.Connection, settings: Settings) -> None:
    """Fail unless the index was built with EMBEDDING_MODEL; checked once per process.

    An empty index has nothing to compare yet (search finds nothing), so it is
    checked again on the next search.
    """
    key = (settings.database_url, settings.embedding_model)
    if key in _checked_index_models:
        return
    rows = conn.execute("SELECT DISTINCT embedding_model FROM documents ORDER BY 1").fetchall()
    models = [model for (model,) in rows]
    if not models:
        return
    if models != [settings.embedding_model]:
        built = (
            repr(models[0])
            if len(models) == 1
            else f"more than one model ({', '.join(map(repr, models))})"
        )
        raise embeddings.EmbeddingError(
            f"the search index was built with {built}, but queries use "
            f"EMBEDDING_MODEL={settings.embedding_model!r}; rebuild it with `make refresh`"
        )
    _checked_index_models.add(key)


def text_query(query: str) -> str:
    """The query for websearch_to_tsquery, without dashes it would read as NOT."""
    return _NOT_IN_WORD_DASH.sub(" ", query)


def fuse(hits: Iterable[Hit], k: int) -> list[Chunk]:
    """Merge hits from both searches into the best ``k`` chunks (reciprocal rank fusion)."""
    merged: dict[int, Hit] = {}
    for hit in hits:
        seen = merged.get(hit.id)
        merged[hit.id] = hit if seen is None else _merge(seen, hit)
    found = list(merged.values())

    similarities = [h.similarity for h in found if h.similarity is not None]
    # A NaN similarity (undefined cosine) never counts as close enough.
    best = max((s for s in similarities if math.isfinite(s)), default=None)
    if not any(h.text_rank for h in found) and (best is None or best < MIN_SIMILARITY):
        return []

    scored = sorted(((score(h), h) for h in found), key=lambda pair: (-pair[0], pair[1].id))
    return [
        Chunk(url=h.url, title=h.title, heading=h.heading, source=h.source, body=h.body, score=s)
        for s, h in scored[:k]
    ]


def score(hit: Hit) -> float:
    total = sum(1 / (RRF_K + rank) for rank in (hit.vector_rank, hit.text_rank) if rank)
    return total * LIBRA_BOOST if hit.source == "libra" else total


def _merge(a: Hit, b: Hit) -> Hit:
    """One hit for a chunk found twice, keeping its best rank in each search."""

    def best(x, y, pick):
        return x if y is None else y if x is None else pick(x, y)

    return replace(
        a,
        vector_rank=best(a.vector_rank, b.vector_rank, min),
        similarity=best(a.similarity, b.similarity, max),
        text_rank=best(a.text_rank, b.text_rank, min),
    )
