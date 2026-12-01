"""The agent's ``search_docs`` tool.

The model gets numbered results to read and cite; the artifact is every
result as ``chunk.model_dump()`` (see ``contracts``), from which the API lists
each page once, in first-seen order. Numbers continue across the searches for
one question, so ``[n]`` is always the n-th source the API lists. That relies
on the agent running one tool call per turn (``agent.OneToolCallPerTurn``),
so every earlier search is already in the agent's state.
"""

from collections.abc import Sequence
from typing import Any

from langchain.tools import ToolRuntime
from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from slu_hpc_rag.contracts import Chunk
from slu_hpc_rag.retrieval import search

NO_RESULTS = "No relevant documentation found."


def format_results(
    chunks: Sequence[Chunk], seen: Sequence[str] = ()
) -> tuple[str, list[dict[str, Any]]]:
    """Text for the model and the artifact, one number per page.

    ``seen`` is the page URLs earlier searches for this question showed, in
    order; they keep their numbers and new pages continue after them.
    """
    numbers = {url: n for n, url in enumerate(dict.fromkeys(seen), 1)}
    blocks: list[str] = []
    for chunk in chunks:
        number = numbers.setdefault(chunk.url, len(numbers) + 1)
        text = chunk.body.removeprefix(f"{chunk.heading}\n\n")  # the chunker repeats it
        blocks.append(f"[{number}] {label(chunk)}\n{chunk.url}\n{text}")
    return ("\n\n".join(blocks) or NO_RESULTS), [chunk.model_dump() for chunk in chunks]


def label(chunk: Chunk) -> str:
    """``Title — Section``; the heading path starts with the page title, so it isn't repeated."""
    section = chunk.heading.removeprefix(f"{chunk.title} > ")
    if not section or section == chunk.title:
        return chunk.title
    return f"{chunk.title} — {section}"


def seen_urls(messages: Sequence[AnyMessage]) -> list[str]:
    """Page URLs this question's earlier searches showed, in order."""
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    return [
        hit["url"]
        for message in messages[start + 1 :]
        if isinstance(message, ToolMessage) and message.name == "search_docs"
        for hit in message.artifact or []
    ]


@tool(response_format="content_and_artifact")
def search_docs(query: str, runtime: ToolRuntime) -> tuple[str, list[dict[str, Any]]]:
    """Search the cluster's documentation and the Slurm manual.

    Use a short query with the key terms of the question; include exact
    commands, flags or error messages when there are any. Cite results by
    their [n] number.
    """
    return format_results(search(query), seen_urls(runtime.state["messages"]))
