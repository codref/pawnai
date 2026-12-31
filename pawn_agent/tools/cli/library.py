"""library — the saved-articles library (docs/LIBRARY.md) as CliTools.

Subcommands:

* ``search``: find saved articles by meaning (knowledge index) and by the
  console's query words (``tag:pqc site:schneier status:unread …``);
* ``read``: one article's summary, the user's notes and the article text;
* ``save``: save a web page to the library (read by Pawn's browser, then
  tagged and summarised), or a podcast episode link (Spotify, Apple, RSS):
  resolved to the show's own feed and saved by a background job
  (docs/plans/SOURCES.md). ``--podcast SHOW --episode N|TITLE|latest`` finds
  the episode without a link.
"""

from __future__ import annotations

import argparse
import re
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _line(item: dict[str, Any]) -> str:
    tags = " ".join(f"#{t}" for t in item.get("tags") or [])
    bits = [f"[{item['id']}] {item['title']}", item.get("site") or "", item.get("status") or ""]
    if item.get("collection"):
        bits.append(f"collection {item['collection']}")
    if item.get("audio_path"):
        bits.append("narrated")
    if item.get("kind") == "book":
        bits.insert(1, f"book by {item['author']}" if item.get("author") else "book")
    head = " · ".join(b for b in bits if b)
    out = f"- {head}\n  {item['url']}"
    if tags:
        out += f"\n  {tags}"
    if item.get("summary"):
        out += f"\n  {item['summary']}"
    return out


def search(cfg: Any, query: str, *, limit: int) -> str:
    from pawn_server.core import library  # noqa: PLC0415

    found: dict[str, dict[str, Any]] = {}
    for item in library.list_items(cfg, q=query, shelf="all", limit=limit)["items"]:
        found[item["id"]] = item
    words = " ".join(t for t in query.split() if ":" not in t)
    if words:
        try:
            from pawn_core.knowledge_index import search_chunks  # noqa: PLC0415

            hits = search_chunks(cfg, words, limit=limit * 3, kind="library", max_distance=0.6)
        except Exception:  # noqa: BLE001 — embeddings down: keyword hits only
            hits = []
        paths = [h.get("source_ref") for h in hits if h.get("source_ref")]
        if paths:
            with library._get_session(cfg.db_dsn) as db:
                rows = (
                    db.query(library.LibraryItem)
                    .filter(library.LibraryItem.note_path.in_(paths))
                    .all()
                )
                order = {p: i for i, p in enumerate(paths)}
                for row in sorted(rows, key=lambda r: order.get(r.note_path, 99)):
                    found.setdefault(row.id, library.item_view(row))
    items = list(found.values())[:limit]
    if not items:
        return f"No saved articles match {query!r}."
    return f"{len(items)} saved article(s):\n" + "\n".join(_line(i) for i in items)


def read(
    cfg: Any,
    item_id: str,
    *,
    max_chars: int,
    part: int | None = None,
    start: int = 0,
    find: str = "",
) -> str:
    from pawn_server.core import books, library  # noqa: PLC0415

    note = library.read_note(cfg, item_id)
    if note["kind"] == "book":
        # Never the whole text: a card, a stretch of a part, or a few passages.
        if find:
            return books.find_text(cfg, item_id, find)
        if part is not None:
            return books.read(cfg, item_id, part, start=start, limit=max_chars)
        return books.card(cfg, item_id)
    parts = [_line(note), f"Vault note: {note['note_path']}"]
    if note.get("why"):
        parts.append(f"Why it matters: {note['why']}")
    if note.get("key_points"):
        parts.append("Key points:\n" + "\n".join(f"- {p}" for p in note["key_points"]))
    if note.get("notes"):
        parts.append("The user's notes:\n" + note["notes"])
    body = note.get("markdown") or ""
    parts.append(
        "Article:\n"
        + body[:max_chars]
        + ("\n[… cut; pass --max-chars for more]" if len(body) > max_chars else "")
    )
    return "\n\n".join(parts)


def save_source(
    cfg: Any,
    url: str,
    *,
    tags: list[str],
    collection: str,
    guid: str = "",
    feed: str = "",
    podcast: str = "",
    episode: str = "",
    conversation: str = "",
) -> str:
    """A podcast episode, from a link a source resolver claims or by the show's
    name: resolve now, save in a background job (downloads can take minutes)."""
    from pawn_server.cli.sources_commands import describe  # noqa: PLC0415
    from pawn_server.core import sources  # noqa: PLC0415
    from pawn_server.core.sources import job as source_job  # noqa: PLC0415

    if podcast and not (guid and feed):
        bundle = sources.resolve_podcast(podcast, episode, cfg)
        # The job resolves again: hand it the exact episode.
        url = bundle.source_url
        guid, feed = str(bundle.meta.get("guid") or ""), str(bundle.meta.get("feed_url") or "")
    else:
        url = url or feed
        bundle = sources.resolve(url, cfg, guid=guid, feed_url=feed)
    text = describe(bundle)
    if bundle.unavailable:
        return text
    if not bundle.ready:
        return (
            text + "\n\nAsk the user which one, then call library_save again with the "
            "--guid and --feed of their pick."
        )
    if bundle.meta.get("saved_item_id"):
        return text
    jid = source_job.create_row(
        cfg,
        url=url,
        title=bundle.title,
        guid=guid,
        feed_url=feed,
        collection=collection,
        tags=tags,
        conversation=conversation or None,
        origin={"kind": "agent"},
    )
    source_job.spawn_detached(cfg, jid)
    return (
        f"{text}\n\nSaving it to the library in the background (job {jid}); it shows on the "
        "Podcasts shelf when the download ends."
    )


_ERROR_TITLE = re.compile(
    r"^\W*(?:error\s+)?(?:404\b|(?:page|content|site)?\s*(?:was\s+)?not found\b"
    r"|pagina non trovata\b)",
    re.IGNORECASE,
)
#: Longer pages are articles, whatever their title says ("404: the story of …").
_ERROR_PAGE_WORDS = 150


def is_error_page(read_: dict[str, Any]) -> bool:
    """A "page not found" page. The server browser reports no HTTP status, so
    unless a plain fetch gave one this goes by a telling title on a short page."""
    status = read_.get("status")
    if isinstance(status, int) and status in (404, 410):
        return True
    body = str(read_.get("markdown") or read_.get("text") or "")
    words = int(read_.get("word_count") or len(body.split()))
    return words < _ERROR_PAGE_WORDS and bool(
        _ERROR_TITLE.search(str(read_.get("title") or "").strip())
    )


def save(cfg: Any, url: str, *, tags: list[str], collection: str) -> str:
    from pawn_server.core import library  # noqa: PLC0415
    from pawn_server.core import link_preview as lp  # noqa: PLC0415

    read_ = lp.read_page(url, cfg=cfg)
    if is_error_page(read_):
        raise ValueError(
            f"{url} is a 'page not found' page, so nothing was saved. Do not guess "
            "addresses: use a link copied from a page you opened, or ask the user for one."
        )
    item, created = library.save(cfg, read_, origin={"kind": "agent"})
    if tags or collection:
        fields: dict[str, Any] = {}
        if tags:
            fields["tags"] = list(item["tags"]) + tags
        if collection:
            fields["collection"] = collection
        item = library.patch(cfg, item["id"], fields)
    if cfg.library.auto_enrich and item["enrich_status"] != "done":
        item = library.enrich(cfg, item["id"])
    verb = "Saved" if created else "Already in the library; refreshed"
    return f"{verb}:\n{_line(item)}\nVault note: {item['note_path']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="library", description="The saved-articles library.")
    parser.add_argument("--config", default=None)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_search = sub.add_parser("search", help="Find saved articles")
    p_search.add_argument("--query", required=True)
    p_search.add_argument("--limit", type=int, default=8)
    p_read = sub.add_parser("read", help="Read one saved article")
    p_read.add_argument("--id", required=True)
    p_read.add_argument("--max-chars", type=int, default=12000)
    p_read.add_argument("--part", type=int, default=None, help="A book's part, from its contents")
    p_read.add_argument("--from", dest="start", type=int, default=0, help="Offset in the part")
    p_read.add_argument("--find", default="", help="Passages of a book about these words")
    p_save = sub.add_parser("save", help="Save a web page to the library")
    p_save.add_argument("--url", default="")
    p_save.add_argument("--podcast", default="", help="Podcast: the show's name (no link needed)")
    p_save.add_argument("--episode", default="", help="With --podcast: number, title or latest")
    p_save.add_argument("--tags", default="", help="Comma separated tags to add")
    p_save.add_argument("--collection", default="")
    p_save.add_argument("--guid", default="", help="Podcast: the picked candidate's guid")
    p_save.add_argument("--feed", default="", help="Podcast: the picked candidate's feed")
    args = parser.parse_args(argv)
    try:
        cfg = load_agent_config(args.config)
        if args.cmd == "search":
            print_out(search(cfg, args.query, limit=args.limit))
        elif args.cmd == "read":
            print_out(
                read(
                    cfg,
                    args.id,
                    max_chars=args.max_chars,
                    part=args.part,
                    start=args.start,
                    find=args.find,
                )
            )
        else:
            from pawn_server.core import sources  # noqa: PLC0415

            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            by_name = bool(args.podcast or (args.guid and args.feed))
            if not args.url and not by_name:
                return fail("give --url, or --podcast SHOW --episode NUMBER|TITLE|latest")
            if by_name or sources.claims(args.url, cfg):
                print_out(
                    save_source(
                        cfg,
                        args.url,
                        tags=tags,
                        collection=args.collection,
                        guid=args.guid,
                        feed=args.feed,
                        podcast=args.podcast,
                        episode=args.episode,
                    )
                )
            else:
                print_out(save(cfg, args.url, tags=tags, collection=args.collection))
        return 0
    except Exception as exc:
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
