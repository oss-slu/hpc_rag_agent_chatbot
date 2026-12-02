# slu-hpc-rag

An assistant that answers questions about Saint Louis University's HPC cluster
using the cluster's official documentation, and cites the page it got each
answer from.

> **Status:** early. The assistant answers documentation questions from the
> search index, with citations. It doesn't write or check job scripts yet,
> and each question is answered on its own (no follow-ups).

## How it works

1. **Ingest.** `make refresh` reads a snapshot of the documentation (one
   Markdown file per page), splits the pages into sections, embeds them, and
   rebuilds the index in Postgres with pgvector. Documents are keyed by a fixed
   name, not their URL, which can change with every update.
2. **Retrieve.** Questions are matched against the stored sections using both
   vector similarity and Postgres full-text search, which catches exact terms
   like partition names and `sbatch` flags.
3. **Answer.** A chat model answers from the retrieved sections only, cites
   their URLs, and says so when the docs don't cover a question. Development
   uses the team's OpenAI-compatible gateway; any other OpenAI-compatible
   server, or Claude's API, also works. `CHAT_MODEL` and `LLM_BASE_URL` pick
   the model.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Docker.

```sh
make setup      # install dependencies
make test       # run unit tests (no API key or database needed)

make db         # start Postgres + pgvector
make migrate    # create the tables
cp .env.example .env   # set the chat model (see below)
make serve      # http://localhost:8000/docs
```

`make serve` needs the chat model settings in `.env`: `CHAT_MODEL` and
`LLM_BASE_URL` (plus `LLM_API_KEY` if needed) for any OpenAI-compatible
endpoint, or `ANTHROPIC_API_KEY` when `CHAT_MODEL` is an `anthropic:` model.

Run `make` on its own to see every command.

### Build the search index

Set `EMBEDDING_MODEL` and `EMBEDDING_BASE_URL` (plus `EMBEDDING_API_KEY` if
the server needs one) in `.env`, then point `make refresh` at a snapshot
folder. Snapshots live under `data/`, which is never committed.

```sh
uv run python -m slu_hpc_rag.ingest.chunking --dry-run data/snapshots/<date>   # counts only
make refresh SNAPSHOT=data/snapshots/<date>
```

```text
pages:  … (libra …, slurm …)
chunks: …
model:  <EMBEDDING_MODEL> (1024 dimensions)
time:   …s
```

Each refresh is a full rebuild. Every chunk is embedded first; only then are
all rows replaced, in one transaction, so if anything fails the old index is
left as it was. Vectors that don't have exactly `EMBEDDING_DIMENSIONS` numbers
are refused, and so is a database with pending migrations (run `make migrate`).
Pages with no text (only headings or links) are still recorded, without chunks,
and listed in a warning; a snapshot with no text at all is refused. If two
refreshes run at the same time, their database replacements run one after
the other; embedding can overlap.

### Search

`retrieval.search(query, k=8)` returns the `k` most relevant chunks
(`contracts.Chunk`), best first. One SQL query runs two searches:

- the 20 chunks nearest the query's embedding (cosine distance, `<=>`), and
- the 20 best full-text matches (`websearch_to_tsquery`, same `english`
  configuration as the index), which catch exact flags and names.

The two rankings are merged with reciprocal rank fusion,
`score = sum(1 / (60 + rank))`, and chunks from the cluster's own docs
(`source = 'libra'`) are boosted ×1.2. If no chunk matches the words and the
nearest one has a cosine similarity below 0.3, the result is empty.

The first search in a process checks that the index was built with
`EMBEDDING_MODEL` (`documents.embedding_model`). If it was built with another
model, or with more than one, search fails with an error asking you to rebuild
the index with `make refresh`. An empty index just finds nothing. The check
runs once per process, so restart the API after changing `EMBEDDING_MODEL`
(or after rebuilding the index with another model).

The query is embedded with `EMBEDDING_QUERY_PREFIX` in front (documents never
get it). Qwen3-Embedding, for example, wants an instruction there:

```sh
EMBEDDING_QUERY_PREFIX="Instruct: Given a question about using an HPC cluster, retrieve documentation passages that answer it\nQuery: "
```

The agent's `search_docs` tool (`slu_hpc_rag/tools/search_docs.py`) gives the
model numbered results (`[n] title — heading`, URL, text) and returns each
result as `chunk.model_dump()`; the API lists each page once as the sources
shown with the answer. Numbers continue across the searches for one question,
so `[n]` is always the n-th source. The pages an answer cites, sent in `done`,
are its Sources list. If the model ends its answer with its own list anyway (a
Sources heading followed only by `[n] …` entries or bare links), that list is
dropped from the stream and the saved answer. Anything else stays, even right
after a Sources line, like steps or a sentence with a link in it. With no results it says
`No relevant documentation found.` The agent must search before it answers,
runs at most 3 searches per question, and after 5 model calls without an
answer replies that it couldn't answer and to contact SLU Research Computing.

## Chat UI

A Streamlit chat page in `ui/` that streams answers from `/ask`, lists the
source pages, and sends 👍/👎 to `/feedback`.

```sh
make ui-fake   # made-up answers, no API or API key needed
make ui        # against the API at API_URL (default http://localhost:8000)
```

Open http://localhost:8501. To build the image: `docker build -f ui/Dockerfile .`

## API

| Method | Path        | Request                                         | Response |
|--------|-------------|-------------------------------------------------|----------|
| GET    | `/health`   |                                                 | `{"status": "ok", "version": ...}` |
| POST   | `/ask`      | `{"question": "..."}` (up to 16,000 characters) | `text/event-stream` (below); 422 invalid input |
| POST   | `/feedback` | `{"answer_id": "...", "rating": 1 \| -1, "comment": "..."}` (comment optional) | 204; 404 unknown id; 422 invalid input |

`/ask` streams server-sent events, one `data: <json>` line each:

```text
data: {"type": "token", "text": "Use "}          # answer text, repeated while writing
data: {"type": "done", "answer_id": "…", "sources": [{"title": "…", "url": "…"}], "findings": []}
data: {"type": "error", "message": "The assistant is unavailable."}   # instead of done, on failure
```

The event helpers live in `slu_hpc_rag/stream.py`, and the shared types
(`Chunk` for search results, `Finding` for script-checker results) in
`slu_hpc_rag/contracts.py`. `stream.fake_stream()` yields a canned answer for
front-end work.

Every answer is logged in the `answers` table (question, answer, sources, tool
calls, model, latency and any rating). No usernames or IP addresses are stored.
Pass `answer_id` from `done` to `/feedback` to rate it.

```sh
curl -N -X POST localhost:8000/ask -H 'Content-Type: application/json' \
  -d '{"question": "How do I submit a batch job?"}'
```

## Configuration

Settings come from environment variables or `.env`. See
[`.env.example`](.env.example).

| Variable            | Default                          |
|---------------------|----------------------------------|
| `ANTHROPIC_API_KEY` | none (required for Claude models) |
| `DATABASE_URL`      | `postgresql://hpc:hpc@localhost:5432/hpc_rag` |
| `CHAT_MODEL`        | `anthropic:claude-sonnet-5-5`; `openai:<model>` for an OpenAI-compatible server |
| `LLM_BASE_URL`      | none; the OpenAI-compatible server's URL, required for `openai:` models (an error with Claude) |
| `LLM_API_KEY`       | none; only for an OpenAI-compatible server that needs a key |
| `CORS_ORIGINS`      | none (CORS disabled)             |
| `TEMPERATURE`       | none (provider default; Claude Sonnet 5.5+ accepts no other value) |
| `EMBEDDING_MODEL`   | none (not decided yet; required by `make refresh`). The name the server knows it by, e.g. `embed` (no `openai:` prefix) |
| `EMBEDDING_BASE_URL`| none; the OpenAI-compatible embeddings server's URL. Required by `make refresh` (never falls back to OpenAI's API) |
| `EMBEDDING_API_KEY` | none; only for a server that needs a key |
| `EMBEDDING_QUERY_PREFIX` | none; put in front of search queries only (e.g. Qwen3's `Instruct: …\nQuery: `) |
| `EMBEDDING_DIMENSIONS` | `1024`; always sent as `dimensions` and checked on every vector. Must match the database's vector column |

Local data (`data/`, `eval/data/`, `eval/results/`) is git-ignored; never
commit documentation snapshots or evaluation questions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
