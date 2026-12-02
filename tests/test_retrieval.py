import math
import re
import statistics
import time

import psycopg
import pytest

from slu_hpc_rag import db, retrieval
from slu_hpc_rag.config import Settings
from slu_hpc_rag.contracts import Chunk
from slu_hpc_rag.embeddings import EmbeddingError
from slu_hpc_rag.retrieval import MIN_SIMILARITY, Hit, fuse, search, text_query

SETTINGS = Settings(embedding_model="fake-embedder")


def hit(id, source="slurm", **ranks) -> Hit:
    url = f"https://example.edu/{id}/"
    return Hit(id, url, f"Page {id}", f"Page {id} > S", source, "body", **ranks)


def ids(chunks: list[Chunk]) -> list[str]:
    return [c.url.split("/")[3] for c in chunks]


def never_called(text):
    raise AssertionError("the query should not be embedded")


@pytest.fixture(autouse=True)
def fresh_process(monkeypatch):
    """Every test starts as if the process had never checked the index."""
    monkeypatch.setattr(retrieval, "_checked_index_models", set())


# --- fusion (no database) ---


def test_found_by_both_searches_beats_found_by_one():
    hits = [
        hit("vector-only", vector_rank=1, similarity=0.9),
        hit("both", vector_rank=2, similarity=0.8, text_rank=2),
        hit("text-only", text_rank=1),
    ]
    chunks = fuse(hits, k=8)
    assert ids(chunks) == ["both", "text-only", "vector-only"]  # ties: lower id first
    assert chunks[0].score == pytest.approx(1 / 62 + 1 / 62)
    assert chunks[1].score == pytest.approx(1 / 61)


def test_libra_boost_flips_a_near_tie_only():
    near_tie = [
        hit("slurm", vector_rank=1, similarity=0.9),
        hit("libra", "libra", vector_rank=2, similarity=0.89),
    ]
    assert ids(fuse(near_tie, k=8)) == ["libra", "slurm"]
    assert fuse(near_tie, k=8)[0].score == pytest.approx(1.2 / 62)

    clear_lead = [
        hit("slurm", vector_rank=1, similarity=0.9, text_rank=1),
        hit("libra", "libra", vector_rank=10, similarity=0.5),
    ]
    assert ids(fuse(clear_lead, k=8)) == ["slurm", "libra"]


def test_a_chunk_found_twice_is_returned_once():
    from_vector = hit("a", vector_rank=3, similarity=0.7)
    from_text = hit("a", text_rank=1)
    chunks = fuse([from_vector, hit("b", vector_rank=1, similarity=0.9), from_text], k=8)
    assert ids(chunks) == ["a", "b"]
    assert chunks[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_merging_keeps_the_best_rank_of_each_kind():
    chunks = fuse([hit("a", vector_rank=5, similarity=0.5), hit("a", vector_rank=2)], k=1)
    assert chunks[0].score == pytest.approx(1 / 62)


def test_returns_at_most_k():
    hits = [hit(f"p{i}", vector_rank=i, similarity=0.9) for i in range(1, 21)]
    assert ids(fuse(hits, k=3)) == ["p1", "p2", "p3"]


@pytest.mark.parametrize(
    "hits, found",
    [
        ([], False),
        ([hit("a", vector_rank=1, similarity=MIN_SIMILARITY - 0.01)], False),
        ([hit("a", vector_rank=1, similarity=MIN_SIMILARITY)], True),
        ([hit("a", vector_rank=1, similarity=0.05), hit("b", text_rank=1)], True),
    ],
    ids=["nothing", "too-far", "close-enough", "word-match"],
)
def test_nothing_relevant_returns_nothing(hits, found):
    assert bool(fuse(hits, k=8)) is found


def test_undefined_similarity_is_never_close_enough():
    assert fuse([hit("a", vector_rank=1, similarity=math.nan)], k=8) == []
    nan_and_far = [
        hit("a", vector_rank=1, similarity=math.nan),
        hit("b", vector_rank=2, similarity=0.1),
    ]
    assert fuse(nan_and_far, k=8) == []


# --- search() without a database ---


class RecordingConnection:
    """Answers the index-model check with ``models`` and every search with no rows."""

    def __init__(self, *models):
        self.params = None
        self.models = [(m,) for m in models]
        self.model_checks = 0
        self.rows = []

    def execute(self, sql, params=None):
        if "embedding_model" in sql:
            self.model_checks += 1
            self.rows = self.models
        else:
            self.params = params
            self.rows = []
        return self

    def fetchall(self):
        return self.rows


@pytest.mark.parametrize("query, k", [("", 8), ("   \n", 8), ("sbatch", 0)])
def test_blank_query_or_zero_k_needs_no_lookup(query, k):
    assert search(query, k, settings=SETTINGS, embed_query=never_called) == []


def test_query_parameters():
    conn = RecordingConnection()
    result = search(
        "sbatch -N 2 --time=1:00 x-y",
        settings=SETTINGS,
        embed_query=lambda t: [0.5] * 1024,
        conn=conn,
    )
    assert result == []
    assert conn.params["text"] == "sbatch  N 2   time=1:00 x-y"  # dashes would mean NOT
    assert conn.params["embedding"] == "[" + ",".join(["0.5"] * 1024) + "]"
    assert conn.params["pool"] == 20


def search_with(conn, settings=SETTINGS):
    return search("x", settings=settings, embed_query=lambda t: [0.5] * 1024, conn=conn)


def test_index_built_with_another_model_is_refused():
    message = (
        "index was built with 'other-embedder', but queries use "
        "EMBEDDING_MODEL='fake-embedder'; rebuild it with `make refresh`"
    )
    with pytest.raises(EmbeddingError, match=re.escape(message)):
        search_with(RecordingConnection("other-embedder"))


def test_index_built_with_more_than_one_model_is_refused():
    conn = RecordingConnection("fake-embedder", "other-embedder")
    with pytest.raises(EmbeddingError, match=r"more than one model \('fake-embedder', 'other"):
        search_with(conn)


def test_index_model_is_checked_once_per_process():
    conn = RecordingConnection("fake-embedder")
    search_with(conn)
    search_with(conn)
    assert conn.model_checks == 1
    # Another model (e.g. a test with other settings) is checked on its own.
    with pytest.raises(EmbeddingError, match="rebuild it"):
        search_with(conn, Settings(embedding_model="other-embedder"))


def test_empty_index_is_not_a_mismatch_and_is_checked_again():
    conn = RecordingConnection()
    assert search_with(conn) == []
    conn.models = [("other-embedder",)]  # make refresh ran with another model meanwhile
    with pytest.raises(EmbeddingError, match="rebuild it"):
        search_with(conn)


# One of each kind: a flag, a flag after punctuation, a long flag, a dash
# inside a word (kept), a dash on its own, and a dash ending a word.
FLAG_QUERIES = {
    "-N": " N",
    "(-N)": "( N)",
    "--mem-per-cpu=2": "  mem-per-cpu=2",
    "gres-foo": "gres-foo",
    "x - y": "x   y",
    "trailing-": "trailing ",
}


@pytest.mark.parametrize("query, expected", FLAG_QUERIES.items())
def test_dashes_outside_words_are_dropped(query, expected):
    assert text_query(query) == expected


@pytest.mark.parametrize(
    "vector",
    [[0.0] * 1024, [math.nan] + [0.5] * 1023, [math.inf] + [0.5] * 1023],
    ids=["zeros", "nan", "inf"],
)
def test_query_vector_without_a_direction_is_refused(vector):
    with pytest.raises(EmbeddingError, match="all zeros or not finite"):
        search("zxqv nonsense", settings=SETTINGS, embed_query=lambda t: vector, conn=object())


def test_query_vector_of_the_wrong_size_is_refused():
    with pytest.raises(EmbeddingError, match="2560 dimensions"):
        search("x", settings=SETTINGS, embed_query=lambda t: [0.5] * 2560, conn=object())


# --- against a made-up index ---


def axis(*weights: tuple[int, float]) -> list[float]:
    """A unit vector with the given weights on the given axes."""
    vector = [0.0] * 1024
    for i, w in weights:
        vector[i] = w
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector]


PAGES = [
    # slug, source, heading, text, vector
    ("requests", "slurm", "Requests", "Use --gres-foo=2 to ask for two widgets.", axis((0, 1))),
    ("storage", "slurm", "Storage", "Scratch space is cleaned every week.", axis((1, 1))),
    ("quotas", "slurm", "Quotas", "Each group has a fixed allocation of hours.", axis((2, 1))),
    ("manual", "slurm", "Manual", "Alpha settings for the scheduler.", axis((5, 1))),
    ("nodes", "slurm", "Nodes", "Set the node count with -N.", axis((7, 1))),
]
# Only in the boost test: in an index this small any libra chunk is a near-tie,
# because x1.2 lifts a libra chunk ranked up to about 13th above a Slurm one ranked 1st.
GUIDE = ("guide", "libra", "Guide", "Beta settings for the scheduler.", axis((5, 0.95), (6, 0.31)))


def add_pages(database_url, pages):
    with psycopg.connect(database_url) as conn:
        for slug, source, heading, text, vector in pages:
            conn.execute(
                "INSERT INTO documents (slug, entry_url, title, source, retrieved_at,"
                " embedding_model) VALUES (%s, %s, %s, %s, now(), 'fake-embedder')",
                (slug, f"https://example.edu/{slug}/", heading, source),
            )
            conn.execute(
                "INSERT INTO chunks (doc_slug, source_url, heading, ordinal, body, embedding)"
                " VALUES (%s, %s, %s, 0, %s, %s::vector)",
                (
                    slug,
                    f"https://example.edu/{slug}/",
                    heading,
                    f"{heading}\n\n{text}",
                    str(vector),
                ),
            )


@pytest.fixture
def index(database_url):
    db.migrate(database_url)
    add_pages(database_url, PAGES)
    return Settings(database_url=database_url, embedding_model="fake-embedder")


def find(settings, query, vector, **kwargs) -> list[str]:
    return ids(search(query, settings=settings, embed_query=lambda text: vector, **kwargs))


@pytest.mark.db
def test_exact_rare_token_is_found_first(index):
    # The query's meaning points at the storage page; only the words point at the flag.
    assert find(index, "what does --gres-foo do", axis((1, 1)))[0] == "requests"


@pytest.mark.db
def test_meaning_finds_the_right_chunk_without_shared_words(index):
    found = find(index, "how long do my temporary files survive", axis((1, 0.9), (0, 0.1)))
    assert found[0] == "storage"


@pytest.mark.db
def test_nonsense_returns_nothing(index):
    assert find(index, "zxqv blorf", axis((900, 1))) == []


@pytest.mark.db
def test_libra_boost_flips_a_near_tie(index):
    add_pages(index.database_url, [GUIDE])
    # The Slurm manual is the nearest chunk, the libra guide a close second.
    found = search("zxqv", settings=index, embed_query=lambda text: axis((5, 1)))
    assert ids(found)[:2] == ["guide", "manual"]
    assert found[0].score == pytest.approx(1.2 / 62)  # 2nd by meaning, then boosted
    assert found[1].score == pytest.approx(1 / 61)


@pytest.mark.db
@pytest.mark.parametrize("query", ["the and of", "( - )"])
def test_queries_without_search_terms_still_work(index, query):
    assert find(index, query, axis((2, 1)))[0] == "quotas"  # by meaning alone


@pytest.mark.db
@pytest.mark.parametrize("query", ["-N", "what is (-N)?"])
def test_a_flag_is_searched_for_not_excluded(index, query):
    # The query's meaning points nowhere; only the words can find the page.
    assert find(index, query, axis((900, 1)))[0] == "nodes"


@pytest.mark.db
def test_cleaned_queries_never_negate(database_url):
    # Every way a dash can start a word: bare, after ( [ " and a comma, doubled, trailing.
    query = '-x -y (-z) [--w] "-v" a,-u no -not trailing-'
    with psycopg.connect(database_url) as conn:
        (tsquery,) = conn.execute(
            "SELECT websearch_to_tsquery('english', %s)::text", (text_query(query),)
        ).fetchone()
    assert "!" not in tsquery


@pytest.mark.db
def test_results_have_every_field_set(index):
    with psycopg.connect(index.database_url) as conn:  # a caller's own connection
        chunks = search("widgets", settings=index, embed_query=lambda t: axis((0, 1)), conn=conn)
    first = chunks[0]
    assert (first.url, first.title, first.heading, first.source, first.body) == (
        "https://example.edu/requests/",
        "Requests",
        "Requests",
        "slurm",
        "Requests\n\nUse --gres-foo=2 to ask for two widgets.",
    )
    assert first.score == pytest.approx(2 / 61)  # 1st by meaning and by words
    for chunk in chunks:
        assert all(getattr(chunk, field) not in (None, "") for field in Chunk.model_fields)
    assert [c.score for c in chunks] == sorted((c.score for c in chunks), reverse=True)


@pytest.mark.db
def test_index_of_another_model_is_refused(index):
    with pytest.raises(EmbeddingError, match="built with 'fake-embedder'.*make refresh"):
        find(index.model_copy(update={"embedding_model": "other-embedder"}), "x", axis((0, 1)))


@pytest.mark.db
def test_empty_index_finds_nothing_without_a_mismatch(database_url):
    db.migrate(database_url)
    settings = Settings(database_url=database_url, embedding_model="any-embedder")
    assert find(settings, "widgets", axis((0, 1))) == []


@pytest.mark.db
def test_search_is_quick(index):
    with psycopg.connect(index.database_url) as conn:
        times = []
        for _ in range(20):
            started = time.perf_counter()
            search(
                "--gres-foo widgets", settings=index, embed_query=lambda t: axis((0, 1)), conn=conn
            )
            times.append(time.perf_counter() - started)
    assert statistics.median(times) < 1
