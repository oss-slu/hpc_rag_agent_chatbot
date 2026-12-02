"""Rebuild the search index from a documentation snapshot.

    make refresh SNAPSHOT=data/snapshots/2026-09-30

Every page is chunked and embedded first. Only when all of that has worked are
the documents and chunks tables replaced, in one transaction, so a failure at
any point leaves the old index as it was (and searchable meanwhile).
"""

import argparse
import hashlib
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import psycopg

from slu_hpc_rag import db
from slu_hpc_rag.config import Settings, get_settings
from slu_hpc_rag.embeddings import EmbeddingError, embed
from slu_hpc_rag.ingest.chunking import DocChunk, Page, load_snapshot, split

Embedder = Callable[[Sequence[str]], list[list[float]]]

EMPTY_PAGES_SHOWN = 10  # names listed in the warning about pages without chunks

_INSERT_DOCUMENT = """
INSERT INTO documents (slug, entry_url, current_url, content_sha256, embedding_model,
                       indexed_at, title, source, retrieved_at)
VALUES (%s, %s, %s, %s, %s, now(), %s, %s, %s)
"""
_INSERT_CHUNK = """
INSERT INTO chunks (doc_slug, source_url, heading, ordinal, body, embedding)
VALUES (%s, %s, %s, %s, %s, %s::vector)
"""


@dataclass(frozen=True)
class Summary:
    pages: int
    libra_pages: int
    chunks: int
    model: str
    dimensions: int
    seconds: float
    empty_pages: tuple[str, ...] = ()  # stored, but nothing on them to search


def refresh(
    snapshot: str | Path, *, settings: Settings | None = None, embedder: Embedder | None = None
) -> Summary:
    """Replace the whole index with the snapshot's pages. Uses ``embed`` unless given another."""
    started = time.perf_counter()
    settings = settings or get_settings()
    pages = load_snapshot(snapshot)
    if not settings.embedding_model:
        raise EmbeddingError("EMBEDDING_MODEL is not set; see .env.example.")
    dimensions = settings.embedding_dimensions
    retrieved = {page.slug: _retrieved_at(page) for page in pages}
    per_page = {page.slug: split(page) for page in pages}
    # A page with no text (e.g. only links or headings) still gets its documents
    # row; it just has no chunks. A snapshot with no text at all is a mistake.
    empty = tuple(slug for slug, chunks in per_page.items() if not chunks)
    chunks = [chunk for page in pages for chunk in per_page[page.slug]]
    if not chunks:
        raise ValueError(f"no text to index: all {len(pages)} pages have zero chunks")

    # Cheap checks first, so a long embedding run isn't wasted on a bad database.
    with psycopg.connect(settings.database_url) as conn:
        _check_schema(conn, dimensions)

    vectors = (embedder or (lambda texts: embed(texts, settings=settings)))(
        [chunk.body for chunk in chunks]
    )
    if len(vectors) != len(chunks) or any(len(v) != dimensions for v in vectors):
        raise EmbeddingError(f"expected {len(chunks)} vectors of {dimensions} dimensions")

    with psycopg.connect(settings.database_url, autocommit=True) as conn, conn.transaction():
        # A second refresh running at the same time waits here for this one to
        # commit, instead of failing on duplicate keys.
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('refresh'))")
        _replace_all(conn, pages, retrieved, chunks, vectors, settings.embedding_model)

    return Summary(
        pages=len(pages),
        libra_pages=sum(page.source == "libra" for page in pages),
        chunks=len(chunks),
        model=settings.embedding_model,
        dimensions=dimensions,
        seconds=time.perf_counter() - started,
        empty_pages=empty,
    )


def _retrieved_at(page: Page) -> datetime:
    try:
        when = datetime.fromisoformat(page.retrieved)
    except ValueError:
        raise ValueError(
            f"{page.slug}: Retrieved time {page.retrieved!r} is not an ISO 8601 timestamp"
        ) from None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _check_schema(conn: psycopg.Connection, dimensions: int) -> None:
    """Fail unless every migration has run and the vector column fits the model."""
    if conn.execute("SELECT to_regclass('schema_migrations')").fetchone() == (None,):
        raise ValueError("the database has no tables yet; run `make migrate`")
    done = {row[0] for row in conn.execute("SELECT name FROM schema_migrations")}
    pending = [name for name, _ in db.migration_files() if name not in done]
    if pending:
        raise ValueError(f"run `make migrate` first; pending: {', '.join(pending)}")
    (column,) = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = 'chunks'::regclass AND attname = 'embedding'"
    ).fetchone()
    if column != f"vector({dimensions})":
        raise ValueError(
            f"chunks.embedding is {column} but EMBEDDING_DIMENSIONS is {dimensions};"
            " a model of another size needs a new migration"
        )


def _replace_all(
    conn: psycopg.Connection,
    pages: list[Page],
    retrieved: dict[str, datetime],
    chunks: list[DocChunk],
    vectors: list[list[float]],
    model: str,
) -> None:
    # DELETE rather than TRUNCATE: searches keep reading the old rows until commit.
    conn.execute("DELETE FROM documents")  # chunks go with them (ON DELETE CASCADE)
    with conn.cursor() as cur:
        cur.executemany(
            _INSERT_DOCUMENT,
            [
                (
                    page.slug,
                    page.url,
                    page.url,
                    hashlib.sha256(page.markdown.encode()).hexdigest(),
                    model,
                    page.title,
                    page.source,
                    retrieved[page.slug],
                )
                for page in pages
            ],
        )
        cur.executemany(
            _INSERT_CHUNK,
            [
                (c.slug, c.url, c.heading, c.ordinal, c.body, _vector(v))
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )


def _vector(values: list[float]) -> str:
    return "[" + ",".join(repr(x) for x in values) + "]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="slu-hpc-rag-refresh",
        description="Embed a documentation snapshot and rebuild the search index.",
    )
    parser.add_argument("snapshot", type=Path, help="snapshot folder (or its markdown/ folder)")
    args = parser.parse_args(argv)
    try:
        summary = refresh(args.snapshot)
    except (OSError, ValueError, EmbeddingError, psycopg.Error) as err:
        print(f"error: {err}", file=sys.stderr)
        print("The old index was left unchanged.", file=sys.stderr)
        return 1
    slurm = summary.pages - summary.libra_pages
    print(f"pages:  {summary.pages} (libra {summary.libra_pages}, slurm {slurm})")
    print(f"chunks: {summary.chunks}")
    print(f"model:  {summary.model} ({summary.dimensions} dimensions)")
    print(f"time:   {summary.seconds:.1f}s")
    if summary.empty_pages:
        names = ", ".join(summary.empty_pages[:EMPTY_PAGES_SHOWN])
        more = len(summary.empty_pages) - EMPTY_PAGES_SHOWN
        names += f", and {more} more" if more > 0 else ""
        count = len(summary.empty_pages)
        pages = "1 page has" if count == 1 else f"{count} pages have"
        print(f"warning: {pages} no chunks: {names}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
