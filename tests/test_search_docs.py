import json
import re

from langchain.tools import ToolRuntime
from langchain_core.messages import AIMessage, HumanMessage

from slu_hpc_rag.contracts import Chunk
from slu_hpc_rag.tools import search_docs as tool_module
from slu_hpc_rag.tools.search_docs import NO_RESULTS, format_results, label, search_docs


def chunk(page: str, heading: str, text: str, score: float = 0.1) -> Chunk:
    title = page.title()
    return Chunk(
        url=f"https://example.edu/{page}/",
        title=title,
        heading=f"{title} > {heading}",
        source="libra",
        body=f"{title} > {heading}\n\n{text}",
        score=score,
    )


RESULTS = [
    chunk("batch", "Scripts", "Submit with sbatch."),
    chunk("gpus", "Requests", "Ask for GPUs with --gres."),
    chunk("batch", "Arrays", "Use --array for similar jobs."),
]
SECOND = [
    chunk("gpus", "Limits", "At most four GPUs per job."),
    chunk("storage", "Scratch", "Write temporary files to scratch."),
]
SEARCHES = {"submit": RESULTS, "gpus": SECOND}


def labels(text: str) -> list[tuple[int, str]]:
    """Each result's ``[n]`` and the URL under it."""
    return [(int(n), url) for n, url in re.findall(r"^\[(\d+)\] .*\n(\S+)$", text, re.M)]


def test_results_are_numbered_per_page():
    text, _ = format_results(RESULTS)
    assert text.split("\n\n") == [
        "[1] Batch — Scripts\nhttps://example.edu/batch/\nSubmit with sbatch.",
        "[2] Gpus — Requests\nhttps://example.edu/gpus/\nAsk for GPUs with --gres.",
        "[1] Batch — Arrays\nhttps://example.edu/batch/\nUse --array for similar jobs.",
    ]


def test_label_does_not_repeat_the_title():
    def labelled(heading: str) -> str:
        c = Chunk(url="u", title="Batch jobs", heading=heading, source="libra", body="x", score=0)
        return label(c)

    assert labelled("Batch jobs") == "Batch jobs"  # the page's top section
    assert labelled("Batch jobs > Arrays > Limits") == "Batch jobs — Arrays > Limits"
    assert labelled("Other page > Arrays") == "Batch jobs — Other page > Arrays"


def test_artifact_is_every_chunk_dumped_in_order():
    _, artifact = format_results(RESULTS)
    assert artifact == [c.model_dump() for c in RESULTS]
    assert json.loads(json.dumps(artifact)) == artifact  # JSON-safe agent state


def test_pages_seen_earlier_keep_their_numbers():
    seen = [
        "https://example.edu/batch/",
        "https://example.edu/gpus/",
        "https://example.edu/batch/",
    ]
    text, _ = format_results(SECOND, seen)
    assert labels(text) == [(2, "https://example.edu/gpus/"), (3, "https://example.edu/storage/")]


def test_chunk_without_heading():
    bare = Chunk(
        url="https://example.edu/a/",
        title="A",
        heading="",
        source="slurm",
        body="Text.",
        score=0.1,
    )
    assert format_results([bare])[0] == "[1] A\nhttps://example.edu/a/\nText."


def test_no_results():
    assert format_results([]) == (NO_RESULTS, [])
    assert NO_RESULTS == "No relevant documentation found."


def test_model_sees_only_the_query():
    assert search_docs.tool_call_schema.model_json_schema()["properties"].keys() == {"query"}


def searching(call_id: str, *queries: str, same_id: bool = False) -> AIMessage:
    """A model turn calling search_docs once per query."""
    calls = [
        {
            "name": "search_docs",
            "args": {"query": q},
            "id": call_id if same_id else f"{call_id}-{i}",
        }
        for i, q in enumerate(queries)
    ]
    return AIMessage(content="", tool_calls=calls)


def call(query: str, history=(), call_id: str = "c1", in_turn: bool = True):
    """Run the tool as the agent would, after the messages in ``history``."""
    turn = [searching(call_id, query)] if in_turn else []
    runtime = ToolRuntime(
        state={"messages": [*history, *turn]},
        context=None,
        config={},
        stream_writer=lambda _: None,
        tool_call_id=f"{call_id}-0",
        store=None,
    )
    args = {"query": query, "runtime": runtime}
    return search_docs.invoke(
        {"type": "tool_call", "name": "search_docs", "args": args, "id": f"{call_id}-0"}
    )


def fake_search(monkeypatch) -> list[str]:
    asked: list[str] = []
    monkeypatch.setattr(tool_module, "search", lambda q: asked.append(q) or SEARCHES.get(q, []))
    return asked


def test_tool_returns_text_and_chunks(monkeypatch):
    asked = fake_search(monkeypatch)
    message = call("submit", [HumanMessage("How do I submit?")])
    assert asked == ["submit"]
    assert message.name == "search_docs"
    assert (message.content, message.artifact) == format_results(RESULTS)


def test_tool_called_outside_a_model_turn(monkeypatch):
    asked = fake_search(monkeypatch)
    message = call("submit", in_turn=False)
    assert asked == ["submit"]
    assert (message.content, message.artifact) == format_results(RESULTS)


def test_tool_with_nothing_found(monkeypatch):
    fake_search(monkeypatch)
    message = call("zxqv", [HumanMessage("?")])
    assert (message.content, message.artifact) == (NO_RESULTS, [])


def test_second_search_continues_the_numbering(monkeypatch):
    fake_search(monkeypatch)
    question = [HumanMessage("How do I submit a GPU job?")]
    first = call("submit", question, "c1")
    assert sorted(set(labels(first.content))) == [
        (1, "https://example.edu/batch/"),
        (2, "https://example.edu/gpus/"),
    ]
    second = call("gpus", [*question, searching("c1", "submit"), first], "c2")
    assert labels(second.content) == [
        (2, "https://example.edu/gpus/"),
        (3, "https://example.edu/storage/"),
    ]


def test_call_id_reused_in_a_later_turn_still_continues(monkeypatch):
    fake_search(monkeypatch)
    question = [HumanMessage("How do I submit a GPU job?")]
    first = call("submit", question, "same")
    second = call("gpus", [*question, searching("same", "submit"), first], "same")
    assert labels(second.content) == [
        (2, "https://example.edu/gpus/"),
        (3, "https://example.edu/storage/"),
    ]


def test_numbering_starts_over_for_a_new_question(monkeypatch):
    fake_search(monkeypatch)
    earlier = call("submit", [HumanMessage("first question")], "c1")
    history = [HumanMessage("first question"), searching("c1", "submit"), earlier]
    history += [AIMessage("Use sbatch [1]."), HumanMessage("second question")]
    message = call("gpus", history, "c2")
    assert labels(message.content) == [
        (1, "https://example.edu/gpus/"),
        (2, "https://example.edu/storage/"),
    ]
