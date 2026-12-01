import pytest

from slu_hpc_rag.citations import (
    SourcesFilter,
    cited_numbers,
    cited_sources,
    split_sources,
    without_uncited_sources,
)

PAGES = [{"title": t, "url": f"https://example.edu/{t}"} for t in ("a", "b", "c")]


def test_cited_numbers_skip_code():
    text = "Use sbatch [1] and [2, 3].\n```\necho ${arr[4]}\n```\nSee `x[5]`."
    assert cited_numbers(text) == {1, 2, 3}


@pytest.mark.parametrize(
    "heading", ["Sources", "**Sources:**", "## Sources", "Sources: [1] a", "Source:"]
)
def test_a_sources_list_is_found(heading):
    assert split_sources(f"Use sbatch [1].\n\n{heading}\n[1] a") == (
        "Use sbatch [1].\n\n",
        f"{heading}\n[1] a",
    )


@pytest.mark.parametrize(
    "text", ["Sources of error vary [1].", "```\nSources:\n```", "Use the sources: none."]
)
def test_other_lines_are_not_a_sources_list(text):
    assert split_sources(text) == (text, "")


def test_cited_sources_are_the_cited_pages_with_their_numbers():
    numbered = [{**page, "number": n} for n, page in enumerate(PAGES, 1)]
    assert cited_sources("Use c [3], then a [1].", PAGES) == [numbered[0], numbered[2]]
    assert cited_sources("Use x [7].", PAGES) == []  # not a page it was shown
    assert cited_sources("Not found.\n\nSources\n[3] c", PAGES) == []  # the list isn't a citation


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        ("Not found.\n\nSources:\n[1] a", "Not found."),
        ("Use a [1].\n\nSources:\n[1] a", "Use a [1].\n\nSources:\n[1] a"),
        ("Not found.", "Not found."),
        ("Source: the docs.\nUse a [1].\n\nSources:\n[1] a", None),  # only the last list counts
    ],
)
def test_the_list_is_dropped_only_when_nothing_is_cited(text, kept):
    assert without_uncited_sources(text) == (kept or text)


@pytest.mark.parametrize(
    "text",
    [
        "Not found. squeue won't say.\n\n**Sources:**\n[1] a: https://example.edu/a",
        "Use `sbatch` [1].\n\n## Sources\n1. [a](https://example.edu/a)",
        "Sources of error vary; see [2].\nsource code is elsewhere.",
    ],
)
def test_streamed_pieces_add_up_and_hold_the_list_back(text):
    stream = SourcesFilter()
    before_end = "".join(stream.feed(ch) for ch in text)  # worst case: one character at a time
    assert before_end + stream.end() == without_uncited_sources(text)
    assert "https" not in before_end  # the list waits for the end
