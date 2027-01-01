"""Print a book file's title, author, language and pages as JSON.

Run as a script (``python -I book_meta.py epub|pdf FILE``) by
:func:`pawn_server.core.browser.downloads.book_meta`, because the file comes
from the web: memory, CPU time and what is read from the archive are limited,
and a crash or a hang costs one short-lived process.
"""

import json
import posixpath
import re
import resource
import sys
import zipfile
from typing import Any
from urllib.parse import unquote

MAX_XML = 2_000_000
MEMORY = 1024 * 1024 * 1024
CPU_S = 15


def _text(value: Any, limit: int = 300) -> str:
    return " ".join(str(value or "").split())[:limit]


def _xml(archive: zipfile.ZipFile, name: str) -> Any:
    from lxml import etree

    with archive.open(name) as handle:
        data = handle.read(MAX_XML + 1)
    if len(data) > MAX_XML:
        raise ValueError("too much XML")
    parser = etree.XMLParser(
        resolve_entities=False, no_network=True, load_dtd=False, huge_tree=False, recover=True
    )
    return etree.fromstring(data, parser)


def epub(path: str) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        box = _xml(archive, "META-INF/container.xml")
        roots = box.xpath("//*[local-name()='rootfile']/@full-path")
        opf = _xml(archive, posixpath.normpath(unquote(str(roots[0]))))

    def first(tag: str) -> str:
        found = opf.xpath(f"//*[local-name()='metadata']/*[local-name()='{tag}']")
        return _text("".join(found[0].itertext())) if found else ""

    authors = opf.xpath("//*[local-name()='metadata']/*[local-name()='creator']")
    return {
        "title": first("title"),
        "author": _text(", ".join(_text("".join(a.itertext())) for a in authors[:4])),
        "publisher": first("publisher"),
        "lang": first("language")[:16],
        "published": first("date")[:10],
    }


def pdf(path: str) -> dict[str, Any]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    if reader.is_encrypted:
        reader.decrypt("")
    out: dict[str, Any] = {"pages": len(reader.pages)}
    info = reader.metadata
    if info:
        title = _text(info.title)
        # Word processors leave "Microsoft Word - draft3.doc" and the like.
        if title and not re.search(r"\.(docx?|indd|tex|dvi|qxd)$|^untitled", title, re.I):
            out["title"] = title
        out["author"] = _text(info.author)
    return out


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_S, CPU_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    print(json.dumps((epub if sys.argv[1] == "epub" else pdf)(sys.argv[2])))
