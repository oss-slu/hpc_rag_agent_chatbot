import pytest

from slu_hpc_rag.citations import (
    SourcesFilter,
    cited_numbers,
    cited_sources,
    split_sources,
    without_sources,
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
    assert cited_sources(STEPS_AFTER_SOURCE_LINE, PAGES) == [numbered[0]]


# A trailing bibliography: a Sources heading followed only by references. A
# reference is "[n] ..." or a line that is nothing but a URL or one [title](url).
BIBLIOGRAPHIES = {
    "numbered": ("Use a [1].\n\nSources:\n[1] a", "Use a [1]."),
    "uncited": ("Not found.\n\nSources:\n[1] a", "Not found."),
    "bold-heading": (
        "Not found. squeue won't say.\n\n**Sources:**\n[1] a: https://example.edu/a",
        "Not found. squeue won't say.",
    ),
    "markdown-links": (
        "Use `sbatch` [1].\n\n## Sources\n1. [a](https://example.edu/a)\n- [b](https://example.edu/b)\n",
        "Use `sbatch` [1].",
    ),
    "bare-urls": (
        "Use a [1].\n\nSources:\n- https://example.edu/a\n* <https://example.edu/b>\nhttps://example.edu/c",
        "Use a [1].",
    ),
    "inline": ("Use a [1].\n\nSources: [1] a, https://example.edu/a", "Use a [1]."),
    "inline-url": ("Use a [1].\n\nSource: https://example.edu/a\n", "Use a [1]."),
    "crlf": ("Use sbatch [1].\r\n\r\nSources\r\n[1] https://example.edu/a", "Use sbatch [1]."),
    "crlf-bold": (
        "Use a [1].\r\n\r\n**Sources:**\r\n- [a](https://example.edu/a)\r\n",
        "Use a [1].",
    ),
    "two-lists-at-the-end": (
        "Use a [1].\n\nSources:\n[1] a\n\n**Sources**\n- [b](https://example.edu/b)",
        "Use a [1].",
    ),
}

# Text after a Sources line that isn't a reference is answer content.
STEPS_AFTER_SOURCE_LINE = (
    "Use these steps [1].\n\nSource: the batch documentation [1].\n\n"
    "1. Save job.sh.\n2. Run sbatch job.sh."
)
KEPT = {
    "steps-after-a-source-line": STEPS_AFTER_SOURCE_LINE,
    "notes-under-a-sources-heading": (
        "Submit it with sbatch [1].\n\n## Sources\n\n- The batch page explains each flag.\n"
        "- The partitions page lists the limits.\n\nIf the job stays pending, check squeue [2]."
    ),
    "list-followed-by-more-answer": (
        "Use a [1].\n\nSources:\n[1] a: https://example.edu/a\n\nThen run b [2]."
    ),
    "not-a-heading": "Sources of error vary; see [2].\nsource code is elsewhere.",
    "in-code": "Write this file [1]:\n```\nSources:\n[1] https://example.edu/a\n```",
    "no-list": "Not found.",
    "crlf-no-list": "Use sbatch [1].\r\nThen wait.\r\n",
    # Lines that contain or end in a link are answer text, not references.
    "steps-with-links-after-a-source-url": (
        "Use these steps [1].\n\nSource: https://example.edu/batch\n\n"
        "1. Download the template from https://example.edu/template.sh\n"
        "2. Submit it as described in [the batch guide](https://example.edu/submit)"
    ),
    "prose-with-a-link-after-a-source-url": (
        "Submit it with sbatch [1].\n\nSource: https://example.edu/batch\n\n"
        "If the job stays pending, check the reasons at https://example.edu/pending"
    ),
    "inline-list-then-answer": "Use a [1].\n\nSources: [1] a\n\nThen run b [2].",
    # The heading line's own text is answer text unless it's a reference.
    "source-sentence-at-the-end": "Use a [1].\n\nSource: the batch documentation [1].",
    # Could be a reference or answer text; when in doubt, it's kept.
    "title-then-url": "Use a [1].\n\nSources:\n1. Batch jobs (https://example.edu/a)",
    "title-colon-url": (
        "Use a [1].\n\nSources\n- a — https://example.edu/a\nb: https://example.edu/b"
    ),
}


@pytest.mark.parametrize(("text", "kept"), BIBLIOGRAPHIES.values(), ids=BIBLIOGRAPHIES.keys())
def test_a_trailing_bibliography_is_dropped_cited_or_not(text, kept):
    assert without_sources(text) == kept


@pytest.mark.parametrize("text", KEPT.values(), ids=KEPT.keys())
def test_answer_text_after_a_sources_line_is_kept(text):
    assert without_sources(text) == text


def test_only_the_trailing_list_is_dropped():
    # An earlier list followed by more answer stays; only the list that ends the answer goes.
    first = "Use a [1].\n\nSources:\n[1] a: https://example.edu/a\n\nAlso b [2]."
    assert without_sources(first + "\n\nSources:\n[2] b: https://example.edu/b") == first


def streamed(pieces) -> tuple[str, str]:
    """What SourcesFilter sends before the end, and in total."""
    stream = SourcesFilter()
    before_end = "".join(stream.feed(piece) for piece in pieces)
    return before_end, before_end + stream.end()


ALL = {**BIBLIOGRAPHIES, **{name: (text, text) for name, text in KEPT.items()}}


@pytest.mark.parametrize(("text", "kept"), ALL.values(), ids=ALL.keys())
def test_stream_matches_the_saved_answer_one_character_at_a_time(text, kept):
    before_end, total = streamed(text)  # worst case: one character at a time
    assert total == kept == without_sources(text)
    assert kept.startswith(before_end)


@pytest.mark.parametrize(("text", "kept"), ALL.values(), ids=ALL.keys())
def test_stream_matches_the_saved_answer_at_every_split_point(text, kept):
    # Includes a split between \r and \n in the CRLF answers.
    for i in range(len(text) + 1):
        before_end, total = streamed([text[:i], text[i:]])
        assert total == kept, i
        assert kept.startswith(before_end), i


@pytest.mark.parametrize(
    "name", ["bold-heading", "markdown-links", "bare-urls", "inline-url", "crlf", "crlf-bold"]
)
def test_the_list_is_never_sent(name):
    text, _ = BIBLIOGRAPHIES[name]
    assert "https" not in streamed(text)[1]
