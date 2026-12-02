import json
from uuid import UUID, uuid4

import anyio
import psycopg
import pytest
from conftest import MemoryAnswerStore, ScriptedModel, calls_tool
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from slu_hpc_rag import db
from slu_hpc_rag.agent import GAVE_UP, build_agent
from slu_hpc_rag.answers import AnswerRecord, PostgresAnswerStore
from slu_hpc_rag.api import create_app
from slu_hpc_rag.contracts import Chunk
from slu_hpc_rag.tools import search_docs as docs_tool
from ui.settings import MAX_QUESTION_LENGTH

BATCH = {"title": "Batch jobs", "url": "https://example.edu/batch"}
GPU = {"title": "GPU jobs", "url": "https://example.edu/gpu"}
BATCH_1, GPU_2 = {**BATCH, "number": 1}, {**GPU, "number": 2}  # as the API sends them


@tool(response_format="content_and_artifact")
def search_docs(query: str):
    """Search the documentation."""
    return "[1] Batch jobs\n[2] GPU jobs", [BATCH, GPU, BATCH]


class BrokenAgent:
    def astream(self, *args, **kwargs):
        raise RuntimeError("secret internal detail")


class BrokenStore(MemoryAnswerStore):
    async def save(self, record):
        raise RuntimeError("secret database detail")


def events(resp) -> list[dict]:
    return [json.loads(line[len("data: ") :]) for line in resp.iter_lines() if line]


def ask(client, question="How do I submit a job?"):
    with client.stream("POST", "/ask", json={"question": question}) as resp:
        return resp, events(resp)


def app_with(*replies: str | AIMessage, store=None) -> TestClient:
    """An app whose agent replies from a script and can call the fake search_docs."""
    script = (r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies)
    agent = build_agent(ScriptedModel(messages=iter(script)), [search_docs])
    return TestClient(create_app(agent=agent, store=store or MemoryAnswerStore()))


def test_health():
    client = TestClient(create_app(agent=object()))
    body = client.get("/health").json()
    assert body["status"] == "ok"


LONG = "Submit batch jobs with sbatch [1] and GPU jobs the same way [2]. " + "Ask for less. " * 30
SHORT = "Use sbatch [1]."


def test_ask_streams_tokens_then_done():
    store = MemoryAnswerStore()
    client = app_with(calls_tool("search_docs", query="submit"), LONG, store=store)
    resp, evs = ask(client)

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    types = [e["type"] for e in evs]
    assert types.count("token") > 10  # streamed, not sent in one piece
    assert types[-1] == "done" and types.count("done") == 1
    assert "".join(e["text"] for e in evs if e["type"] == "token") == LONG

    done = evs[-1]
    assert done["sources"] == [BATCH_1, GPU_2]  # de-duplicated, numbered as cited
    assert done["findings"] == []

    saved = store.answers[UUID(done["answer_id"])]
    assert saved.question == "How do I submit a job?"
    assert saved.answer == LONG
    assert saved.sources == [BATCH_1, GPU_2]
    assert saved.tool_calls == [{"name": "search_docs", "args": {"query": "submit"}}]
    assert saved.model == "anthropic:claude-sonnet-5-5"
    assert saved.latency_ms >= 0


def test_short_answer_arrives_whole():
    _, evs = ask(app_with(SHORT))
    assert evs[0] == {"type": "token", "text": SHORT}
    assert evs[-1]["type"] == "done"


def test_ask_streams_claude_style_content_blocks():
    blocks = [{"type": "thinking", "thinking": "hidden"}]
    blocks += [{"type": "text", "text": word} for word in LONG.split(" ")]
    _, evs = ask(app_with(AIMessage(content=blocks)))
    tokens = [e["text"] for e in evs if e["type"] == "token"]
    assert len(tokens) > 10
    assert "".join(tokens) == "".join(LONG.split(" "))
    assert "hidden" not in json.dumps(evs)


def test_text_before_a_tool_call_is_not_streamed():
    preamble = AIMessage(
        content=[
            {"type": "text", "text": "Let me search the docs."},
            {"type": "tool_use", "id": "c1", "name": "search_docs", "input": {"query": "q"}},
        ],
        tool_calls=[{"name": "search_docs", "args": {"query": "q"}, "id": "c1"}],
    )
    store = MemoryAnswerStore()
    _, evs = ask(app_with(preamble, LONG, store=store))
    assert "".join(e["text"] for e in evs if e["type"] == "token") == LONG
    assert store.answers[UUID(evs[-1]["answer_id"])].answer == LONG


def test_ask_rejects_empty_question():
    client = TestClient(create_app(agent=object()))
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_ask_accepts_a_long_question():
    resp, evs = ask(app_with(SHORT), "x" * 10_000)  # e.g. a pasted job script
    assert resp.status_code == 200
    assert evs[-1]["type"] == "done"


def test_ask_rejects_a_question_over_16000_characters():
    client = TestClient(create_app(agent=object()))
    assert client.post("/ask", json={"question": "x" * 16_001}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 20_000}).status_code == 422


def test_chat_box_allows_exactly_what_the_api_accepts():
    resp, _ = ask(app_with(SHORT), "x" * MAX_QUESTION_LENGTH)
    assert resp.status_code == 200
    too_long = {"question": "x" * (MAX_QUESTION_LENGTH + 1)}
    assert TestClient(create_app(agent=object())).post("/ask", json=too_long).status_code == 422


@pytest.mark.parametrize(
    "client",
    [
        lambda: TestClient(create_app(agent=BrokenAgent(), store=MemoryAnswerStore())),
        lambda: app_with("Use sbatch.", store=BrokenStore()),
    ],
    ids=["agent-fails", "store-fails"],
)
def test_failure_sends_error_event_without_details(client, caplog):
    resp, evs = ask(client())
    assert resp.status_code == 200  # the stream has already started
    assert evs[-1] == {"type": "error", "message": "The assistant is unavailable."}
    assert "done" not in [e["type"] for e in evs]
    assert "secret" not in json.dumps(evs)
    assert "secret" in caplog.text  # details go to the log only


def test_feedback_rates_a_known_answer():
    store = MemoryAnswerStore()
    answer_id = anyio.run(
        store.save, AnswerRecord(question="q", answer="a", model="m", latency_ms=1)
    )
    client = TestClient(create_app(agent=object(), store=store))

    resp = client.post(
        "/feedback", json={"answer_id": str(answer_id), "rating": -1, "comment": "wrong"}
    )
    assert resp.status_code == 204
    assert resp.content == b""
    assert store.ratings[answer_id] == (-1, "wrong")


def test_feedback_unknown_answer_is_404():
    client = TestClient(create_app(agent=object(), store=MemoryAnswerStore()))
    resp = client.post("/feedback", json={"answer_id": str(uuid4()), "rating": 1})
    assert resp.status_code == 404


@pytest.mark.parametrize(
    "body",
    [
        {"answer_id": str(uuid4()), "rating": 0},
        {"answer_id": str(uuid4()), "rating": 5},
        {"answer_id": str(uuid4()), "rating": "1"},
        {"answer_id": "not-a-uuid", "rating": 1},
        {"answer_id": str(uuid4()), "rating": 1, "comment": "x" * 2001},
    ],
)
def test_feedback_rejects_invalid_input(body):
    client = TestClient(create_app(agent=object(), store=MemoryAnswerStore()))
    assert client.post("/feedback", json=body).status_code == 422


@pytest.mark.db
def test_ask_then_thumbs_down_end_to_end(database_url):
    db.migrate(database_url)
    client = app_with("Use sbatch.", store=PostgresAnswerStore(database_url))
    _, evs = ask(client)
    answer_id = evs[-1]["answer_id"]

    resp = client.post("/feedback", json={"answer_id": answer_id, "rating": -1})
    assert resp.status_code == 204
    with psycopg.connect(database_url) as conn:
        row = conn.execute(
            "SELECT question, answer, rating FROM answers WHERE id = %s", (answer_id,)
        ).fetchone()
    assert row == ("How do I submit a job?", "Use sbatch.", -1)


def test_cors_is_off_unless_configured():
    client = TestClient(create_app(agent=object()))
    resp = client.options(
        "/ask",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in resp.headers


def test_cors_allows_configured_origin(monkeypatch):
    monkeypatch.setenv("CORS_ORIGINS", '["https://hpc.slu.edu"]')
    client = TestClient(create_app(agent=object()))
    resp = client.options(
        "/ask",
        headers={"Origin": "https://hpc.slu.edu", "Access-Control-Request-Method": "POST"},
    )
    assert resp.headers["access-control-allow-origin"] == "https://hpc.slu.edu"


STUB = Chunk(
    url="https://example.edu/batch/",
    title="Batch jobs",
    heading="Batch jobs > Submit",
    source="libra",
    body="Batch jobs > Submit\n\nSubmit with sbatch.",
    score=0.5,
)
# The model's reply. Its Sources list is dropped: done's sources are the only list.
CITED = "Submit with `sbatch` [1].\n\nSources\n[1] Batch jobs: https://example.edu/batch/"
CITED_ANSWER = "Submit with `sbatch` [1]."
BLOCKED = "Tool call limit exceeded"  # start of the limit's error ToolMessage


def searching(n: int) -> AIMessage:
    call = {"name": "search_docs", "args": {"query": f"query {n}"}, "id": f"s{n}"}
    return AIMessage(content="", tool_calls=[call])


def docs_app(monkeypatch, *replies: str | AIMessage, store=None):
    """An app with the real agent and search_docs over a stub search.

    Returns the client, the model (to see what it was bound with) and the
    queries searched.
    """
    asked: list[str] = []
    monkeypatch.setattr(docs_tool, "search", lambda q: asked.append(q) or [STUB])
    script = (r if isinstance(r, AIMessage) else AIMessage(content=r) for r in replies)
    model = ScriptedModel(messages=iter(script))
    agent = build_agent(model, [docs_tool.search_docs])
    client = TestClient(create_app(agent=agent, store=store or MemoryAnswerStore()))
    return client, model, asked


def answer_of(evs: list[dict]) -> str:
    return "".join(e["text"] for e in evs if e["type"] == "token")


def test_question_is_answered_from_a_search(monkeypatch):
    store = MemoryAnswerStore()
    client, model, asked = docs_app(monkeypatch, searching(1), CITED, store=store)
    _, evs = ask(client)
    assert asked == ["query 1"]
    assert answer_of(evs) == CITED_ANSWER
    assert "https://example.edu/batch/" not in answer_of(evs)
    assert evs[-1]["sources"] == [
        {"title": "Batch jobs", "url": "https://example.edu/batch/", "number": 1}
    ]
    assert model.tool_choices == ["search_docs", None]  # only the first call is forced
    assert store.answers[UUID(evs[-1]["answer_id"])].answer == CITED_ANSWER


def test_searches_stop_at_three_and_the_model_still_answers(monkeypatch):
    store = MemoryAnswerStore()
    replies = [searching(n) for n in range(1, 5)]
    client, model, asked = docs_app(monkeypatch, *replies, CITED, store=store)
    _, evs = ask(client)
    assert asked == ["query 1", "query 2", "query 3"]  # the 4th was blocked
    assert answer_of(evs) == CITED_ANSWER
    assert evs[-1]["type"] == "done"
    assert BLOCKED not in json.dumps(evs)
    saved = store.answers[UUID(evs[-1]["answer_id"])]
    assert saved.answer == CITED_ANSWER
    assert len(saved.tool_calls) == 4


def endless_searching():
    return [searching(n) for n in range(1, 20)]


def test_a_model_that_never_answers_gets_the_fixed_reply(monkeypatch):
    store = MemoryAnswerStore()
    client, model, asked = docs_app(monkeypatch, *endless_searching(), store=store)
    _, evs = ask(client)
    assert answer_of(evs) == GAVE_UP
    assert [e["type"] for e in evs] == ["token", "done"]
    assert evs[-1]["sources"] == []  # it cites nothing
    assert asked == ["query 1", "query 2", "query 3"]
    assert len(model.tool_choices) == 5  # model calls
    assert BLOCKED not in json.dumps(evs)
    assert store.answers[UUID(evs[-1]["answer_id"])].answer == GAVE_UP


NOT_FOUND = (
    "I couldn't find how many GPUs one user can have in the documentation. "
    "Please contact SLU Research Computing; they can tell you the current limit "
    "and whether it can be raised for your project."
)


def test_an_answer_that_cites_nothing_gets_no_sources(monkeypatch):
    store = MemoryAnswerStore()
    listed = NOT_FOUND + "\n\n**Sources:**\n[1] Batch jobs: https://example.edu/batch/"
    client, _, _ = docs_app(monkeypatch, searching(1), listed, store=store)
    _, evs = ask(client)
    assert answer_of(evs) == NOT_FOUND  # the model's list is dropped too
    assert evs[-1]["sources"] == []
    saved = store.answers[UUID(evs[-1]["answer_id"])]
    assert (saved.answer, saved.sources) == (NOT_FOUND, [])


@pytest.mark.parametrize(
    "steps",
    [
        "Use these steps [1].\n\nSource: the batch documentation [1].\n\n"
        "1. Save job.sh.\n2. Run sbatch job.sh.",
        "Use these steps [1].\n\nSource: https://example.edu/batch\n\n"
        "1. Download the template from https://example.edu/template.sh\n"
        "2. Submit it as described in [the batch guide](https://example.edu/submit)",
        "Submit it with sbatch [1].\n\nSource: https://example.edu/batch\n\n"
        "If the job stays pending, check the reasons at https://example.edu/pending",
    ],
    ids=["steps", "steps-with-links", "prose-with-a-link"],
)
def test_answer_text_after_a_sources_line_is_streamed_and_saved(monkeypatch, steps):
    # Only a trailing list of references is dropped, never answer content.
    store = MemoryAnswerStore()
    client, _, _ = docs_app(monkeypatch, searching(1), steps, store=store)
    _, evs = ask(client)
    assert answer_of(evs) == steps
    assert [s["number"] for s in evs[-1]["sources"]] == [1]
    assert store.answers[UUID(evs[-1]["answer_id"])].answer == steps


@pytest.mark.parametrize(
    ("answer", "sources"),
    [("Use sbatch [1].", [BATCH_1]), ("Use --gres [2].", [GPU_2]), ("Use sbatch.", [])],
)
def test_sources_are_the_pages_cited_with_their_numbers(answer, sources):
    store = MemoryAnswerStore()
    _, evs = ask(app_with(calls_tool("search_docs", query="q"), answer, store=store))
    assert evs[-1]["sources"] == sources
    assert store.answers[UUID(evs[-1]["answer_id"])].sources == sources


class EchoAnswer(AgentMiddleware):
    """An after_model hook that writes the model's reply back unchanged."""

    def after_model(self, state, runtime):
        return {"messages": [state["messages"][-1]]}

    async def aafter_model(self, state, runtime):
        return self.after_model(state, runtime)


def test_other_middleware_messages_are_not_streamed_again():
    model = ScriptedModel(messages=iter([AIMessage(content="Final.")]))
    agent = create_agent(model, [search_docs], middleware=[EchoAnswer()])
    client = TestClient(create_app(agent=agent, store=MemoryAnswerStore()))
    _, evs = ask(client)
    assert answer_of(evs) == "Final."
    assert evs[-1]["type"] == "done"


@pytest.mark.db
def test_the_fixed_reply_is_logged(monkeypatch, database_url):
    db.migrate(database_url)
    store = PostgresAnswerStore(database_url)
    client, _, _ = docs_app(monkeypatch, *endless_searching(), store=store)
    _, evs = ask(client)
    with psycopg.connect(database_url) as conn:
        row = conn.execute(
            "SELECT answer, sources FROM answers WHERE id = %s", (evs[-1]["answer_id"],)
        ).fetchone()
    assert row == (GAVE_UP, [])


def test_real_agent_is_built_lazily_on_first_question(monkeypatch, scripted_model):
    import slu_hpc_rag.api as api

    built = []

    def fake_build_model(settings):
        built.append(settings.chat_model)
        return scripted_model("ok")

    monkeypatch.setattr(api, "build_model", fake_build_model)
    client = TestClient(api.create_app(store=MemoryAnswerStore()))
    assert built == []  # starting the app needs no API key
    _, evs = ask(client, "hi")
    assert [e["type"] for e in evs] == ["token", "done"]
    assert built == ["anthropic:claude-sonnet-5-5"]


def test_real_agent_searches_the_docs(monkeypatch, scripted_model):
    import slu_hpc_rag.api as api

    given = []
    monkeypatch.setattr(api, "build_model", lambda settings: scripted_model("ok"))
    monkeypatch.setattr(api, "build_agent", lambda model, tools: given.extend(tools) or object())
    client = TestClient(api.create_app(store=MemoryAnswerStore()))
    ask(client, "hi")
    assert given == [docs_tool.search_docs]  # only search; no job-script checker in v1
