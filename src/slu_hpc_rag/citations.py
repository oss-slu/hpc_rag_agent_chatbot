"""Which sources an answer cites, and dropping a "Sources" list the model writes.

``search_docs`` numbers pages in the order the API lists them, so an
answer's ``[n]`` is the n-th page its searches showed. The API sends only the
cited pages, each with the ``number`` the answer uses, so the UI can show them
as [5] and [7]; that is the answer's Sources list. The model is told not to
write one. If it does anyway, a list that ends the answer is dropped from the
stream and the saved answer, since it is written from memory and could
disagree. That list is a Sources heading followed only by ``[n] ...`` entries
or lines that are nothing but a URL or one ``[title](url)`` link. Anything
else after a Sources line, such as steps, notes or a sentence with a link in
it, is answer text and is kept.
"""

import re
from collections.abc import Sequence
from typing import Any

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [1] or [1, 2]
CODE = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`", re.S)  # skipped, so `a[1]` isn't a citation
# A line that starts the list: "Sources", "**Sources:**", "## Sources", "Sources: [1] ...".
# \r? because a CRLF answer has \r before each line end.
HEADING = re.compile(r"^[ \t#*_]*sources?[ \t*_]*(?::|(?:\r?$))", re.I | re.M)
# One reference in the list: "[1] ..." (or "- [1] ..."), or a line or list item
# that is nothing but a URL ("<url>" too) or one [title](url) link. Anything
# else, even a line that contains or ends in a link, is answer text: when in
# doubt, the text is kept.
REFERENCE = re.compile(
    r"(?:[-*+]|\d+\\?[.)])?[ \t]*[*_]*"  # an optional list marker
    r"(?:\[\d+(?:\s*,\s*\d+)*\]"  # [1] ...
    r"|(?:<https?://[^>\s]+>|https?://\S+|\[[^\]\n]*\]\([^)\s]*\))[*_]*$)"  # only a URL or link
)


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


def is_list_line(line: str) -> bool:
    """Whether a line fits in a Sources list: blank, a reference, or a Sources heading."""
    line = line.strip()
    if not line or REFERENCE.match(line):
        return True
    heading = HEADING.match(line)  # "Sources:" alone, or "Sources: [1] ..."
    return heading is not None and is_list_line(line[heading.end() :].lstrip("*_"))


def list_start(text: str, *, complete: bool = True) -> int | None:
    """Where the Sources list that ends ``text`` starts; None if it doesn't end with one.

    That is the first Sources heading (outside code) after which every line,
    to the end, fits in a list; two lists in a row count as one. With
    ``complete=False`` the last line may still grow, so it isn't judged yet.
    """
    for start in headings(text):
        lines = text[start:].split("\n")
        if not complete:
            lines.pop()
        if all(is_list_line(line) for line in lines):
            return start
    return None


def split_sources(text: str) -> tuple[str, str]:
    """``text`` before the Sources list that ends it, and the list ("" if there isn't one)."""
    start = list_start(text)
    if start is None:
        return text, ""
    return text[:start], text[start:]


def without_sources(text: str) -> str:
    """``text`` without the Sources list that ends it, if the model wrote one."""
    body, listing = split_sources(text)
    return body.rstrip() if listing else text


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
    """Stream an answer without the Sources list that ends it.

    Whether a Sources heading starts that list is only known once the lines
    after it are all references up to the end, so text from such a heading
    (or from a line that could still become one, and trailing whitespace) is
    held. Once a line after it turns out to be answer text, the held text is
    sent. ``end`` sends what's left without the list, so the streamed text adds
    up to ``without_sources`` of the whole answer.
    """

    def __init__(self) -> None:
        self.text = ""
        self.sent = 0

    def feed(self, text: str) -> str:
        """Text to send now for one piece of the answer (may be empty)."""
        self.text += text
        stop = list_start(self.text, complete=False)
        if stop is None:
            line = self.text.rfind("\n") + 1
            stop = line if may_start_heading(self.text[line:]) else len(self.text)
        stop = len(self.text[:stop].rstrip())
        out = self.text[self.sent : stop]
        self.sent = max(self.sent, stop)
        return out

    def end(self) -> str:
        """The rest of the answer, once it's complete."""
        out = without_sources(self.text)[self.sent :]
        self.sent = len(self.text)
        return out
