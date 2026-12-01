# Run `make` with no target to list commands.
.PHONY: list setup check fmt test test-all db db-stop migrate refresh serve ui ui-fake image up down

list:
	@awk -F':.*# ' '/^[a-z-]+:.*# /{printf "  %-10s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

setup: # install dependencies into .venv
	uv sync

check: # lint, format check, and lockfile check
	uv lock --check
	uv run ruff check .
	uv run ruff format --check .

fmt: # auto-fix lint and formatting
	uv run ruff check --fix .
	uv run ruff format .

test: # unit tests, no database or API key needed
	uv run pytest -m "not db" --cov

test-all: # all tests; needs `make db` first
	TEST_DATABASE_URL=postgresql://hpc:hpc@localhost:5432/hpc_rag_test uv run pytest --cov

db: # start Postgres+pgvector in Docker
	docker compose up -d --wait db

db-stop: # stop the database container
	docker compose stop db

migrate: # apply database migrations
	uv run slu-hpc-rag-migrate

refresh: # rebuild the search index: make refresh SNAPSHOT=<snapshot folder>
	@if [ -z "$(SNAPSHOT)" ]; then echo "usage: make refresh SNAPSHOT=<snapshot folder>" >&2; exit 2; fi
	uv run slu-hpc-rag-refresh "$(SNAPSHOT)"

serve: # run the API with auto-reload on :8000
	uv run uvicorn slu_hpc_rag.main:app --reload

ui: # run the chat UI on :8501 against the API at API_URL (default localhost:8000)
	uv run --group ui streamlit run ui/app.py

ui-fake: # run the chat UI with made-up answers; no API needed
	FAKE_API=1 uv run --group ui streamlit run ui/app.py

image: # build the Docker image
	docker compose build app

up: # run database + API in Docker
	docker compose up -d --build

down: # stop everything
	docker compose down
