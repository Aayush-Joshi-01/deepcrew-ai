"""Reading documents into plain text."""

from __future__ import annotations

import csv
from html.parser import HTMLParser
from pathlib import Path

from deepcrew.exceptions import KnowledgeError

_SKIPPED_TAGS = {"script", "style", "noscript", "template"}
_EXTRA = "pip install deepcrew-ai[knowledge]"


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._hidden = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIPPED_TAGS:
            self._hidden += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIPPED_TAGS and self._hidden:
            self._hidden -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    """The visible text of a page."""
    extractor = _TextExtractor()
    extractor.feed(html)
    return "\n".join(extractor.parts)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _csv(path: Path) -> str:
    """One paragraph per row, each value labelled with its column."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as handle:
        rows = csv.DictReader(handle)
        return "\n\n".join(
            "; ".join(f"{key}: {value}" for key, value in row.items() if value) for row in rows
        )


def _pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader  # pylint: disable=import-outside-toplevel  # optional
    except ImportError as exc:
        raise KnowledgeError(f"Reading PDF files needs: {_EXTRA}") from exc
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)


def _docx(path: Path) -> str:
    try:
        from docx import Document  # pylint: disable=import-outside-toplevel  # optional
    except ImportError as exc:
        raise KnowledgeError(f"Reading Word files needs: {_EXTRA}") from exc
    return "\n\n".join(p.text for p in Document(str(path)).paragraphs if p.text)


_LOADERS = {
    ".csv": _csv,
    ".html": lambda path: html_to_text(_read(path)),
    ".htm": lambda path: html_to_text(_read(path)),
    ".pdf": _pdf,
    ".docx": _docx,
}


def load_text(path: str | Path) -> str:
    """The text of a file. Unknown types are read as UTF-8 text."""
    path = Path(path)
    if not path.is_file():
        raise KnowledgeError(f"No file {str(path)!r}.")
    return _LOADERS.get(path.suffix.lower(), _read)(path)
