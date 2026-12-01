import pytest

from slu_hpc_rag import db

MIGRATIONS = ["0001_documents.sql", "0002_answers.sql", "0003_document_metadata.sql"]


def test_migrations_are_ordered_and_named():
    names = [name for name, _ in db.migration_files()]
    assert names == sorted(names)
    assert names == MIGRATIONS


@pytest.mark.db
def test_migrate_is_idempotent(database_url):
    assert db.migrate(database_url) == MIGRATIONS
    assert db.migrate(database_url) == []


@pytest.mark.db
def test_migrate_upgrades_a_database_that_has_older_migrations(database_url, monkeypatch):
    import psycopg

    everything = db.migration_files()
    monkeypatch.setattr(db, "migration_files", lambda: everything[:2])
    assert db.migrate(database_url) == MIGRATIONS[:2]
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO documents (slug, entry_url) VALUES ('guide', 'https://example.edu')"
        )

    monkeypatch.setattr(db, "migration_files", lambda: everything)
    assert db.migrate(database_url) == ["0003_document_metadata.sql"]
    with psycopg.connect(database_url) as conn:
        row = conn.execute("SELECT slug, title, source, retrieved_at FROM documents").fetchone()
        assert row == ("guide", None, None, None)  # existing rows survive
        conn.execute("UPDATE documents SET title = 'A', source = 'libra', retrieved_at = now()")
        with pytest.raises(psycopg.errors.CheckViolation):
            conn.execute("UPDATE documents SET source = 'web'")


@pytest.mark.db
def test_schema_supports_hybrid_search(database_url):
    import psycopg

    db.migrate(database_url)
    vec = "[" + ",".join(["0.1"] * 1024) + "]"
    with psycopg.connect(database_url) as conn:
        conn.execute(
            "INSERT INTO documents (slug, entry_url) VALUES ('guide', 'https://example.edu')"
        )
        conn.execute(
            "INSERT INTO chunks (doc_slug, source_url, ordinal, body, embedding)"
            " VALUES ('guide', 'https://example.edu/v2', 0,"
            " 'Submit GPU jobs with sbatch --gres', %s::vector)",
            (vec,),
        )
        by_vector = conn.execute(
            "SELECT source_url FROM chunks ORDER BY embedding <=> %s::vector LIMIT 1", (vec,)
        ).fetchone()
        by_text = conn.execute(
            "SELECT count(*) FROM chunks WHERE body_tsv @@ plainto_tsquery('english', 'gpu jobs')"
        ).fetchone()
        conn.execute("DELETE FROM documents WHERE slug = 'guide'")
        remaining = conn.execute("SELECT count(*) FROM chunks").fetchone()
    assert by_vector == ("https://example.edu/v2",)
    assert by_text == (1,)
    assert remaining == (0,)  # chunks go away with their document


@pytest.mark.db
def test_cli_reports_status(database_url, monkeypatch, capsys):
    from slu_hpc_rag.config import get_settings

    monkeypatch.setenv("DATABASE_URL", database_url)
    get_settings.cache_clear()
    with pytest.raises(SystemExit):
        db.main()
    assert "applied 0001_documents.sql" in capsys.readouterr().out
