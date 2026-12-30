"""Plain text from vault documents (Markdown, text, PDF, DOCX).

Shared by the portal's file index, chat context and the ``note_read`` tool.
"""

from __future__ import annotations

import io
from typing import Optional

TEXT_SUFFIXES = (".md", ".txt", ".json", ".yaml", ".yml", ".csv", ".base", ".canvas", ".log")
DOCUMENT_SUFFIXES = (".pdf", ".docx")


class NoText(Exception):
    """The file has no text that can be read."""


def is_readable_key(key: str) -> bool:
    return key.lower().endswith(TEXT_SUFFIXES + DOCUMENT_SUFFIXES)


def pdf_pages(
    data: bytes, *, first: int = 1, last: Optional[int] = None, max_chars: int = 200_000
) -> tuple[list[tuple[int, str]], int]:
    """``([(page number, text)], page count)`` from *first* to *last*, stopping
    after the page that passes *max_chars*."""
    from pypdf import PdfReader  # noqa: PLC0415

    reader = PdfReader(io.BytesIO(data))
    count = len(reader.pages)
    out: list[tuple[int, str]] = []
    total = 0
    for number in range(max(1, first), min(last or count, count) + 1):
        text = reader.pages[number - 1].extract_text() or ""
        out.append((number, text))
        total += len(text)
        if total > max_chars:
            break
    return out, count


def docx_text(data: bytes) -> str:
    import docx  # noqa: PLC0415

    document = docx.Document(io.BytesIO(data))
    return "\n".join(p.text for p in document.paragraphs)


def document_text(
    key: str, data: bytes, *, first: int = 1, last: Optional[int] = None, max_chars: int = 200_000
) -> str:
    """Text of one file. PDF pages are marked ``--- page N of M ---``."""
    low = key.lower()
    if low.endswith(TEXT_SUFFIXES):
        return data.decode("utf-8", errors="replace")
    if low.endswith(".docx"):
        return docx_text(data)
    if not low.endswith(".pdf"):
        raise NoText(f"{key!r} is not a text file, PDF or DOCX")
    pages, count = pdf_pages(data, first=first, last=last, max_chars=max_chars)
    if not pages:
        raise NoText(f"{key!r} has {count} pages")
    if not any(text.strip() for _, text in pages):
        raise NoText(f"{key!r} has no text layer on these pages (probably a scan)")
    text = "\n\n".join(f"--- page {n} of {count} ---\n{t.strip()}" for n, t in pages)
    end = pages[-1][0]
    if end < min(last or count, count):
        text += f"\n\n(stopped at page {end} of {count}; continue with --pages {end + 1}-)"
    return text
