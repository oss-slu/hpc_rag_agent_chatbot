import shutil
import threading
import time
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from conftest import FakeEmbeddingClient, fake_embed
from psycopg.conninfo import make_conninfo

from slu_hpc_rag import db, embeddings
from slu_hpc_rag.config import Settings, get_settings
from slu_hpc_rag.embeddings import EmbeddingError, embed
from slu_hpc_rag.ingest import refresh as refresh_module
from slu_hpc_rag.ingest.chunking import load_snapshot, split
from slu_hpc_rag.ingest.refresh import main, refresh

SNAPSHOT = Path(__file__).parent / "fixtures" / "snapshot"
HEADER = "<!-- Source: https://example.edu/{0}/ | Retrieved: 2026-09-30T12:00:00Z -->\n"

DOCUMENT_ROWS = (
    "SELECT slug, entry_url, current_url, content_sha256, embedding_model, title, source,"
    " retrieved_at FROM documents ORDER BY slug"
)
CHUNK_ROWS = (
    "SELECT doc_slug, source_url, heading, ordinal, body, embedding::text, body_tsv::text"
    " FROM chunks ORDER BY doc_slug, ordinal"
)


def settings_for(database_url: str = "postgresql://unused", **overrides) -> Settings:
    return Settings(database_url=database_url, embedding_model="fake-embedder", **overrides)


def never_called(texts):
    raise AssertionError("embedder should not be called")


def index(database_url) -> tuple[list, list]:
    """Everything in the index except ids and indexed_at, which change on every run."""
    with psycopg.connect(database_url) as conn:
        return conn.execute(DOCUMENT_ROWS).fetchall(), conn.execute(CHUNK_ROWS).fetchall()


def snapshot_of(tmp_path, **pages: str) -> Path:
    """A snapshot with just these pages."""
    for name, text in pages.items():
        (tmp_path / f"{name}.md").write_text(HEADER.format(name) + text)
    return tmp_path


def snapshot_copy(tmp_path, **pages: str) -> Path:
    folder = tmp_path / "snapshot"
    shutil.copytree(SNAPSHOT, folder)
    for name, text in pages.items():
        (folder / "markdown" / f"{name}.md").write_text(HEADER.format(name) + text)
    return folder


# --- checks before anything is written (no database needed) ---


def test_needs_an_embedding_model():
    with pytest.raises(EmbeddingError, match="EMBEDDING_MODEL is not set"):
        refresh(SNAPSHOT, settings=Settings(), embedder=never_called)


def test_empty_snapshot_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no Markdown pages"):
        refresh(tmp_path, settings=settings_for(), embedder=never_called)


def test_retrieved_time_must_be_a_timestamp(tmp_path):
    (tmp_path / "a.md").write_text("<!-- Source: https://example.edu/a/ | Retrieved: now -->\nA\n")
    with pytest.raises(ValueError, match="'now' is not an ISO 8601 timestamp"):
        refresh(tmp_path, settings=settings_for(), embedder=never_called)


def test_cli_reports_errors(tmp_path, capsys):
    assert main([str(tmp_path / "missing")]) == 1
    err = capsys.readouterr().err
    assert "error: no Markdown pages found" in err
    assert "old index was left unchanged" in err


# --- against a database ---


@pytest.fixture
def migrated(database_url):
    db.migrate(database_url)
    return database_url


@pytest.mark.db
def test_stores_every_chunk_with_page_details(migrated):
    summary = refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)

    pages = load_snapshot(SNAPSHOT)
    expected = [chunk for page in pages for chunk in split(page)]
    assert (summary.pages, summary.chunks) == (3, len(expected))
    assert (summary.model, summary.dimensions) == ("fake-embedder", 1024)

    documents, chunks = index(migrated)
    assert [d[0] for d in documents] == sorted(p.slug for p in pages)
    for slug, entry_url, current_url, sha, model, title, source, retrieved_at in documents:
        page = next(p for p in pages if p.slug == slug)
        assert entry_url == current_url == page.url
        assert len(sha) == 64 and model == "fake-embedder"
        assert title == page.title
        assert source == page.source == "slurm"  # example.edu pages count as Slurm docs
        assert retrieved_at.isoformat() == "2026-09-30T12:00:00+00:00"
    assert len(chunks) == len(expected)
    by_key = {(c.slug, c.ordinal): c for c in expected}
    for doc_slug, url, heading, ordinal, body, _, tsv in chunks:
        chunk = by_key[(doc_slug, ordinal)]
        assert (url, heading, body) == (chunk.url, chunk.heading, chunk.body)
        assert tsv  # full-text column filled in by Postgres

    with psycopg.connect(migrated) as conn:
        dims = conn.execute("SELECT DISTINCT vector_dims(embedding) FROM chunks").fetchall()
        unindexed = conn.execute("SELECT count(*) FROM documents WHERE indexed_at IS NULL")
        indexed = unindexed.fetchone()
    assert dims == [(1024,)]
    assert indexed == (0,)


@pytest.mark.db
def test_page_without_text_is_stored_without_chunks(migrated, tmp_path):
    snapshot = snapshot_of(
        tmp_path,
        content="# Content\n\nJobs are submitted with sbatch.\n",
        index="# Index\n\n## Overview\n",  # e.g. a page that only links elsewhere
    )
    summary = refresh(snapshot, settings=settings_for(migrated), embedder=fake_embed)

    assert (summary.pages, summary.chunks, summary.empty_pages) == (2, 1, ("index",))
    documents, chunks = index(migrated)
    assert [(d[0], d[4], d[5], d[6]) for d in documents] == [
        ("content", "fake-embedder", "Content", "slurm"),
        ("index", "fake-embedder", "Index", "slurm"),
    ]
    assert all(d[7] is not None for d in documents)  # retrieved_at
    assert [(c[0], c[3]) for c in chunks] == [("content", 0)]


@pytest.mark.db
def test_snapshot_without_any_text_is_refused(migrated, tmp_path):
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    before = index(migrated)
    snapshot = snapshot_of(tmp_path, a="# A\n", b="# B\n\n## Overview\n")

    with pytest.raises(ValueError, match="all 2 pages have zero chunks"):
        refresh(snapshot, settings=settings_for(migrated), embedder=never_called)
    assert index(migrated) == before


@pytest.mark.db
def test_second_run_gives_identical_rows(migrated):
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    first = index(migrated)
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    assert index(migrated) == first


@pytest.mark.db
def test_refresh_replaces_pages_that_are_gone(migrated, tmp_path):
    bigger = snapshot_copy(tmp_path, extra="# Extra\n\nText.\n")
    refresh(bigger, settings=settings_for(migrated), embedder=fake_embed)
    assert len(index(migrated)[0]) == 4
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    assert len(index(migrated)[0]) == 3


REFRESH_LOCK = "SELECT pg_advisory_xact_lock(hashtext('refresh'))"
# Backends of one test's refreshes (by application_name) waiting for the refresh lock.
_WAITING_FOR_REFRESH_LOCK = """
SELECT count(*) FROM pg_locks AS l JOIN pg_stat_activity AS a USING (pid)
WHERE l.locktype = 'advisory' AND NOT l.granted AND l.objsubid = 1
  AND ((l.classid::bigint << 32) | l.objid::bigint) = hashtext('refresh')::bigint
  AND a.application_name = %s
"""


def waiting_for_refresh_lock(database_url, application_name) -> int:
    with psycopg.connect(database_url) as conn:
        (count,) = conn.execute(_WAITING_FOR_REFRESH_LOCK, (application_name,)).fetchone()
    return count


@pytest.mark.db
def test_concurrent_refreshes_wait_their_turn(migrated):
    # Two `make refresh` runs at once: the second waits for the first instead
    # of failing with a duplicate key.
    name = f"refresh-test-{uuid4().hex[:8]}"
    settings = settings_for(make_conninfo(migrated, application_name=name))
    errors = []

    def run():
        try:
            refresh(SNAPSHOT, settings=settings, embedder=fake_embed)
        except Exception as err:  # reported below
            errors.append(err)

    runs = [threading.Thread(target=run, daemon=True) for _ in range(2)]
    waiting = 0
    with psycopg.connect(migrated) as holder:
        try:
            holder.execute(REFRESH_LOCK)
            for thread in runs:
                thread.start()
            deadline = time.monotonic() + 10
            while waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.05)
                waiting = waiting_for_refresh_lock(migrated, name)
        finally:
            holder.rollback()  # releases the lock and lets them go
    for thread in runs:
        thread.join(timeout=30)
    assert not any(thread.is_alive() for thread in runs)
    assert waiting == 2
    assert errors == []
    assert len(index(migrated)[0]) == 3


@pytest.mark.db
@pytest.mark.parametrize(
    "client",
    [FakeEmbeddingClient(bad_call=3), FakeEmbeddingClient(bad_call=3, wrong_size=2560)],
    ids=["server-error", "wrong-size"],
)
def test_embedding_failure_halfway_leaves_old_index(migrated, monkeypatch, client):
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    before = index(migrated)
    monkeypatch.setattr(embeddings, "BATCH_SIZE", 2)
    settings = settings_for(migrated)

    def embedder(texts):
        return embed(texts, settings=settings, client=client)

    with pytest.raises(EmbeddingError):
        refresh(SNAPSHOT, settings=settings, embedder=embedder)
    assert len(client.calls) == 3  # two batches had already worked
    assert index(migrated) == before


@pytest.mark.db
def test_vectors_from_any_embedder_are_checked(migrated):
    with pytest.raises(EmbeddingError, match="expected 8 vectors of 1024 dimensions"):
        refresh(SNAPSHOT, settings=settings_for(migrated), embedder=lambda texts: [])
    assert index(migrated) == ([], [])


@pytest.mark.db
def test_insert_failure_halfway_leaves_old_index(migrated, tmp_path):
    refresh(SNAPSHOT, settings=settings_for(migrated), embedder=fake_embed)
    before = index(migrated)
    # Postgres rejects NUL in text, so this page's chunk fails after the old rows
    # were deleted and the other pages were inserted.
    bad = snapshot_copy(tmp_path, **{"zz-bad": "# Bad\n\nText with a \x00 byte.\n"})

    with pytest.raises(psycopg.DataError):
        refresh(bad, settings=settings_for(migrated), embedder=fake_embed)
    assert index(migrated) == before


@pytest.mark.db
def test_unmigrated_database_is_refused_before_embedding(database_url):
    with pytest.raises(ValueError, match="make migrate"):
        refresh(SNAPSHOT, settings=settings_for(database_url), embedder=never_called)


@pytest.mark.db
def test_pending_migration_is_refused_before_embedding(database_url, monkeypatch):
    older = db.migration_files()[:2]
    monkeypatch.setattr(db, "migration_files", lambda: older)
    db.migrate(database_url)
    newer = [*older, ("0003_document_metadata.sql", "")]
    monkeypatch.setattr(db, "migration_files", lambda: newer)
    with pytest.raises(ValueError, match="pending: 0003_document_metadata.sql"):
        refresh(SNAPSHOT, settings=settings_for(database_url), embedder=never_called)


@pytest.mark.db
def test_model_size_must_match_the_column(migrated):
    settings = settings_for(migrated, embedding_dimensions=2560)
    with pytest.raises(ValueError, match=r"vector\(1024\) but EMBEDDING_DIMENSIONS is 2560"):
        refresh(SNAPSHOT, settings=settings, embedder=never_called)


@pytest.mark.db
def test_cli_prints_a_summary(migrated, monkeypatch, capsys):
    monkeypatch.setenv("DATABASE_URL", migrated)
    monkeypatch.setenv("EMBEDDING_MODEL", "fake-embedder")
    get_settings.cache_clear()
    monkeypatch.setattr(refresh_module, "embed", lambda texts, settings: fake_embed(texts))

    assert main([str(SNAPSHOT)]) == 0
    out = capsys.readouterr().out
    chunks = sum(len(split(page)) for page in load_snapshot(SNAPSHOT))
    assert "pages:  3 (libra 0, slurm 3)" in out
    assert f"chunks: {chunks}\n" in out
    assert "model:  fake-embedder (1024 dimensions)" in out
    assert "time:" in out
    assert "warning" not in out


@pytest.mark.db
def test_cli_warns_about_pages_without_chunks(migrated, monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("DATABASE_URL", migrated)
    monkeypatch.setenv("EMBEDDING_MODEL", "fake-embedder")
    get_settings.cache_clear()
    monkeypatch.setattr(refresh_module, "embed", lambda texts, settings: fake_embed(texts))
    empty = {f"e{i:02}": f"# Page {i}\n" for i in range(12)}
    snapshot = snapshot_of(tmp_path, content="# Content\n\nText.\n", **empty)

    assert main([str(snapshot)]) == 0
    out = capsys.readouterr().out
    assert "pages:  13 (libra 0, slurm 13)" in out
    assert "chunks: 1\n" in out
    shown = ", ".join(f"e{i:02}" for i in range(10))
    assert f"warning: 12 pages have no chunks: {shown}, and 2 more\n" in out
