"""Which sources an answer cites, and its "Sources" list.

``search_docs`` numbers pages in the order the API lists them, so an
answer's ``[n]`` is the n-th page its searches showed. The model ends a cited
answer with a "Sources" list. An answer that cites nothing (for example "I
couldn't find that in the documentation") gets no list: the model's is dropped
and the API sends none. The API sends only the cited pages, each with the
``number`` the answer uses, so the UI can show them as [5] and [7].
"""

import re
from collections.abc import Sequence
from typing import Any

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)  # skipped, so `a[1]` isn't a citation
# A line that starts the list: "Sources", "**Sources:**", "## Sources", "Sources: [1] ..."
HEADING = re.compile(r"^[ \t#*_]*sources?[ \t*_]*(?::|$)", re.I | re.M)


def cited_numbers(text: str) -> set[int]:
    """The ``[n]`` numbers ``text`` cites outside code."""
    text = CODE.sub("", text)
    return {int(n) for match in CITATION.finditer(text) for n in match.group(1).split(",")}


def headings(text: str) -> list[int]:
    """Where each line that starts a Sources list begins, outside code."""
    code = [match.span() for match in CODE.finditer(text)]
    return [
        match.start()
        for match in HEADING.finditer(text)
        if not any(start <= match.start() < end for start, end in code)
    ]


def split_sources(text: str) -> tuple[str, str]:
    """``text`` before its last Sources list, and the list ("" if there isn't one)."""
    found = headings(text)
    if not found:
        return text, ""
    return text[: found[-1]], text[found[-1] :]


def without_uncited_sources(text: str) -> str:
    """``text`` without its Sources list if nothing above the list cites a source."""
    body, listing = split_sources(text)
    if listing and not cited_numbers(body):
        return body.rstrip()
    return text


def cited_sources(text: str, sources: Sequence[dict[str, str]]) -> list[dict[str, Any]]:
    """The pages ``text`` cites, in number order, each with its ``number``.

    ``sources`` are the pages the searches showed, in order, so ``[n]`` is
    ``sources[n - 1]``. Numbers that weren't shown, and the model's own
    Sources list, don't count.
    """
    body, _ = split_sources(text)
    numbers = sorted(n for n in cited_numbers(body) if 1 <= n <= len(sources))
    return [{**sources[n - 1], "number": n} for n in numbers]


def may_start_heading(line: str) -> bool:
    """Whether the start of a line could still become a Sources heading."""
    rest = line.lstrip(" \t#*_").lower()
    return "sources".startswith(rest) or re.fullmatch(r"sources?[ \t*_]*", rest) is not None


class SourcesFilter:
    """Stream an answer, but hold back its Sources list until the answer ends.

    Whether the list stays depends on whether the answer cited anything, so
    text from a line that could start a list (and trailing whitespace) is held.
    ``end`` sends what's left, without the list if nothing was cited, so the
    streamed text adds up to ``without_uncited_sources`` of the whole answer.
    """

    def __init__(self) -> None:
        self.text = ""
        self.sent = 0

    def feed(self, text: str) -> str:
        """Text to send now for one piece of the answer (may be empty)."""
        self.text += text
        found = headings(self.text)
        if found:
            stop = found[0]
        else:
            line = self.text.rfind("\n") + 1
            stop = line if may_start_heading(self.text[line:]) else len(self.text)
        stop = len(self.text[:stop].rstrip())
        out = self.text[self.sent : stop]
        self.sent = max(self.sent, stop)
        return out

    def end(self) -> str:
        """The rest of the answer, once it's complete."""
        out = without_uncited_sources(self.text)[self.sent :]
        self.sent = len(self.text)
        return out
