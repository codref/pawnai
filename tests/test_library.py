"""Library (docs/LIBRARY.md): save, enrich, console operations, API."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import (
    ApiSection,
    BrowseConfig,
    CoworkerConfig,
    LibraryConfig,
    TtsConfig,
    PortalConfig,
)
from pawn_agent.utils.db import (
    LibraryCollection,
    LibraryItem,
    LibraryPart,
    LibraryPlaylist,
    LibraryPlaylistEntry,
    PlayerQueue,
)
from pawn_core.config import VaultConfig
from pawn_core.database import Base
from pawn_core.vault import VaultStore, parse_frontmatter
from pawn_server.core import api_server, library
from pawn_server.core import link_preview as lp
from pawn_server.core.portal_models import PORTAL_TABLES
from tests.test_vault_store import FakeS3Client

AUTH = {"Authorization": "Bearer tok"}

ARTICLE = (
    "The agency urges a rapid move to post-quantum key exchange.\n\n"
    "## What to do\n\nInventory every system that relies on elliptic curves.\n"
)


def _read(url: str = "https://blog.example/pqc", **over: Any) -> dict[str, Any]:
    base = {
        "url": url,
        "canonical": url,
        "title": "PQC now",
        "markdown": ARTICLE,
        "byline": "Ada Writer",
        "published": "2026-12-03",
        "site": "Example Blog",
        "lang": "en",
        "word_count": 120,
        "links": [],
        "text": "",
    }
    base.update(over)
    return base


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'library.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(
        engine,
        tables=[
            LibraryItem.__table__,
            LibraryPart.__table__,
            LibraryCollection.__table__,
            LibraryPlaylist.__table__,
            LibraryPlaylistEntry.__table__,
            PlayerQueue.__table__,
            *PORTAL_TABLES,
        ],
    )
    engine.dispose()
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    store.write("Goals.md", "# Goals\n\n## Active\n\n- Migrate to PQC\n", skip_guards=True)
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    monkeypatch.setattr(library, "_index", lambda *a, **k: None)
    monkeypatch.setattr(library, "_after_write", lambda *a, **k: None)
    cfg = SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=0.05, portal_dir=""),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        portal=PortalConfig(),
        coworker=CoworkerConfig(goals_path="Goals.md"),
        library=LibraryConfig(auto_enrich=False),
        tts=TtsConfig(),
        browse=BrowseConfig(),
        agent=SimpleNamespace(sallm=SimpleNamespace(state_dir=str(tmp_path / ".sallm"))),
    )
    return SimpleNamespace(cfg=cfg, store=store)


def _fake_model(tags: list[str], **extra: Any) -> Any:
    seen: list[str] = []

    def complete(_cfg: Any, messages: list[dict], *, session: str) -> str:
        seen.append(messages[0]["content"])
        return (
            "```json\n"
            + json.dumps(
                {
                    "tags": tags,
                    "summary": "The NSA wants PQC now.",
                    "key_points": ["Inventory curves", "Prefer hybrids"],
                    "entities": ["NSA"],
                    "why": "Touches the PQC migration goal.",
                    "relevance": 0.8,
                    **extra,
                }
            )
            + "\n```"
        )

    complete.seen = seen  # type: ignore[attr-defined]
    return complete


def test_save_writes_a_note_and_resave_keeps_the_users_notes(env: SimpleNamespace) -> None:
    item, created = library.save(env.cfg, _read(), origin={"kind": "chat", "ref": "c1"})
    assert created and item["status"] == "unread" and item["enrich_status"] == "pending"
    key = item["note_path"]
    assert key.startswith("Pawn/Library/") and key.endswith("PQC now.md")
    meta, body = parse_frontmatter(env.store.read(key))
    assert meta["pawn"] == "library" and meta["url"] == "https://blog.example/pqc"
    assert "## Notes" in body and "post-quantum key exchange" in body
    assert "> Source: [Example Blog](https://blog.example/pqc) · Ada Writer · 2026-12-03" in body

    # The user writes notes in Obsidian; a re-save refreshes the article only.
    text = env.store.read(key).replace("## Notes\n\n", "## Notes\n\nMy own thoughts.\n", 1)
    env.store.write(key, text)
    again, created = library.save(env.cfg, _read(markdown="A rewritten article body " * 20))
    assert not created and again["id"] == item["id"]
    body = env.store.read(key)
    assert "My own thoughts." in body and "rewritten article body" in body
    assert "post-quantum key exchange" not in body

    note = library.read_note(env.cfg, item["id"])
    assert note["notes"] == "My own thoughts." and "rewritten" in note["markdown"]
    assert library.find_by_url(env.cfg.db_dsn, "https://blog.example/pqc?utm_source=x")


def test_selection_lands_in_notes(env: SimpleNamespace) -> None:
    item, _ = library.save(env.cfg, _read(), selection="Inventory every system")
    note = library.read_note(env.cfg, item["id"])
    assert "> Inventory every system" in note["notes"]


def test_enrich_tags_from_vocabulary_and_respects_rejections(env: SimpleNamespace) -> None:
    other, _ = library.save(env.cfg, _read("https://a.example/x", title="Older"))
    library.patch(env.cfg, other["id"], {"tags": ["cryptography", "policy"]})
    item, _ = library.save(env.cfg, _read())
    model = _fake_model(["Cryptography", "NSA", "post quantum", "spam"])
    library._remember_rejections(env.cfg, ["spam"])
    out = library.enrich(env.cfg, item["id"], complete=model)
    prompt = model.seen[0]
    assert "cryptography" in prompt.split("Existing tags")[1].splitlines()[0]
    assert "spam" in prompt and "Migrate to PQC" in prompt  # rejections + goals
    assert out["tags"] == ["cryptography", "nsa", "post-quantum"]
    assert out["auto_tags"] == out["tags"] and out["enrich_status"] == "done"
    assert out["relevance"] == 0.8 and out["summary"].startswith("The NSA")
    meta, body = parse_frontmatter(env.store.read(out["note_path"]))
    assert meta["tags"] == out["tags"] and meta["summary"].startswith("The NSA")
    assert "## Summary" in body and "- Inventory curves" in body
    assert "[enrich] tags ← cryptography, nsa, post-quantum" in out["enrich_log"][-1]

    # Removing an auto tag rejects it for next time.
    library.patch(env.cfg, item["id"], {"tags": ["cryptography", "post-quantum"]})
    assert "nsa" in library.rejected_tags(env.cfg)


def test_summary_language_setting(env: SimpleNamespace) -> None:
    item = {"title": "T"}
    auto = library.build_enrich_prompt(item, "a", vocabulary=[], rejected=[], goals="")
    assert "article's own language" in auto
    env.cfg.library.summary_language = "it"
    lang = library.summary_language(env.cfg)
    assert lang == "Italian"
    it = library.build_enrich_prompt(item, "a", vocabulary=[], rejected=[], goals="", language=lang)
    assert "in Italian, whatever the article's language" in it


def test_enrich_failure_is_recorded(env: SimpleNamespace) -> None:
    item, _ = library.save(env.cfg, _read())
    out = library.enrich(env.cfg, item["id"], complete=lambda *a, **k: "no json here")
    assert out["enrich_status"] == "failed"
    shelves = library.counts(env.cfg)["shelves"]
    assert shelves["untagged"] == 1 and shelves["intake"] == 1


def test_bulk_ops_with_undo_and_shelves(env: SimpleNamespace) -> None:
    a, _ = library.save(env.cfg, _read("https://a.example/1", title="Alpha piece"))
    b, _ = library.save(
        env.cfg, _read("https://b.example/2", title="Beta piece", markdown="other " * 80)
    )
    out = library.bulk(env.cfg, [a["id"], b["id"]], "tag_add", {"tags": ["Crypto"]})
    assert out["updated"] == 2 and out["undo"]
    assert library.get_item(env.cfg.db_dsn, a["id"])["tags"] == ["crypto"]
    assert library.counts(env.cfg)["shelves"]["intake"] == 0  # triaged by tagging
    library.undo(env.cfg, out["undo"])
    assert library.get_item(env.cfg.db_dsn, a["id"])["tags"] == []
    assert library.counts(env.cfg)["shelves"]["intake"] == 2
    with pytest.raises(library.LibraryError):
        library.undo(env.cfg, out["undo"])

    out = library.bulk(env.cfg, [a["id"]], "status", {"status": "archived"})
    listed = library.list_items(env.cfg, shelf="all")
    assert [i["id"] for i in listed["items"]] == [b["id"]]
    assert library.list_items(env.cfg, shelf="archived")["total"] == 1
    meta, _ = parse_frontmatter(env.store.read(a["note_path"]))
    assert meta["status"] == "archived"

    with pytest.raises(library.LibraryError) as err:
        library.bulk(env.cfg, [b["id"]], "delete", {})
    assert err.value.status_code == 409
    assert library.bulk(env.cfg, [b["id"]], "delete", {"confirm": True}) == {"deleted": 1}
    assert not env.store.exists(b["note_path"])


def test_query_language(env: SimpleNamespace) -> None:
    a, _ = library.save(
        env.cfg, _read("https://schneier.example/a", site="Schneier", title="NSA PQC")
    )
    library.save(
        env.cfg,
        _read("https://other.example/b", site="Other", title="Gardening", markdown="soil " * 80),
    )
    library.patch(env.cfg, a["id"], {"tags": ["pqc"]})
    assert library.parse_query('tag:pqc site:schneier "x" status:unread')["tags"] == ["pqc"]
    hits = library.list_items(env.cfg, q="tag:pqc site:schneier status:unread")
    assert [i["id"] for i in hits["items"]] == [a["id"]]
    assert library.list_items(env.cfg, q="garden")["total"] == 1
    assert library.list_items(env.cfg, q="before:2000-01-01")["total"] == 0


def test_duplicates_and_merge(env: SimpleNamespace) -> None:
    keep, _ = library.save(env.cfg, _read("https://a.example/post"))
    dup, _ = library.save(env.cfg, _read("https://mirror.example/copy"))  # same text
    library.patch(env.cfg, dup["id"], {"tags": ["mirror"]})
    library._append_raw_notes(env.store, dup["note_path"], "A note on the copy.")
    groups = library.duplicates(env.cfg)
    assert len(groups) == 1 and {i["id"] for i in groups[0]} == {keep["id"], dup["id"]}
    merged = library.merge(env.cfg, keep["id"], [keep["id"], dup["id"]])
    assert merged["tags"] == ["mirror"]
    assert "https://mirror.example/copy" in merged["origin"]["aliases"]
    assert "A note on the copy." in library.read_note(env.cfg, keep["id"])["notes"]
    assert library.duplicates(env.cfg) == []
    assert library.find_by_url(env.cfg.db_dsn, "https://mirror.example/copy")["id"] == keep["id"]


def test_tag_rename_merge_and_collections(env: SimpleNamespace) -> None:
    a, _ = library.save(env.cfg, _read("https://a.example/1", title="One"))
    b, _ = library.save(env.cfg, _read("https://b.example/2", title="Two", markdown="two " * 80))
    library.patch(env.cfg, a["id"], {"tags": ["pqc", "nsa"]})
    library.patch(env.cfg, b["id"], {"tags": ["post-quantum"]})
    out = library.rename_tag(env.cfg, "pqc", "post-quantum")
    assert out["updated"] == 1
    assert library.get_item(env.cfg.db_dsn, a["id"])["tags"] == ["post-quantum", "nsa"]
    meta, _ = parse_frontmatter(env.store.read(a["note_path"]))
    assert meta["tags"] == ["post-quantum", "nsa"]
    merges = library.suggest_tag_merges(env.cfg, complete=lambda *a, **k: "{}")
    assert merges == []

    library.bulk(env.cfg, [a["id"], b["id"]], "collection", {"collection": "Crypto"})
    library.patch(env.cfg, a["id"], {"position": 2})
    library.patch(env.cfg, b["id"], {"position": 1})
    ordered = library.list_items(env.cfg, collection="Crypto", sort="position")
    assert [i["id"] for i in ordered["items"]] == [b["id"], a["id"]]
    library.upsert_collection(env.cfg, "Crypto", new_name="Cryptography")
    assert library.get_item(env.cfg.db_dsn, a["id"])["collection"] == "Cryptography"
    assert [c["name"] for c in library.counts(env.cfg)["collections"]] == ["Cryptography"]
    assert library.delete_collection(env.cfg, "Cryptography") == {"released": 2}


def test_check_links(env: SimpleNamespace) -> None:
    ok, _ = library.save(env.cfg, _read("https://a.example/ok"))
    dead, _ = library.save(env.cfg, _read("https://a.example/dead", markdown="gone " * 80))
    moved, _ = library.save(env.cfg, _read("https://a.example/moved", markdown="moved " * 80))

    def fetch(url: str, **_kw: Any) -> dict[str, Any]:
        if url.endswith("dead"):
            return {"url": url, "status": 404}
        if url.endswith("moved"):
            return {"url": "https://a.example/elsewhere", "status": 200}
        return {"url": url, "status": 200}

    assert library.check_links(env.cfg, fetch=fetch) == {"ok": 1, "dead": 1, "moved": 1}
    assert library.get_item(env.cfg.db_dsn, dead["id"])["check_status"] == "dead"
    assert library.counts(env.cfg)["shelves"]["dead"] == 2
    assert library.get_item(env.cfg.db_dsn, ok["id"])["check_status"] == "ok"


def test_scanner_skips_library_notes() -> None:
    from pawn_server.core.vault_scanner import is_library_note

    assert is_library_note("---\npawn: library\nurl: x\n---\n# T\n")
    assert not is_library_note("---\npawn: transcript\n---\n")


def test_api_save_lookup_list_patch(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lp, "read_page", lambda url, cfg, **k: _read(url))
    with TestClient(api_server.create_app(env.cfg)) as client:
        miss = client.get(
            "/v1/portal/library/lookup", params={"url": "https://blog.example/pqc"}, headers=AUTH
        )
        assert miss.json() == {"item": None}
        saved = client.post(
            "/v1/portal/library", json={"url": "https://blog.example/pqc"}, headers=AUTH
        ).json()
        assert saved["created"] and saved["item"]["title"] == "PQC now"
        item_id = saved["item"]["id"]
        hit = client.get(
            "/v1/portal/library/lookup", params={"url": "https://blog.example/pqc"}, headers=AUTH
        )
        assert hit.json()["item"]["id"] == item_id
        listed = client.get("/v1/portal/library", params={"shelf": "intake"}, headers=AUTH).json()
        assert listed["total"] == 1
        got = client.get(f"/v1/portal/library/{item_id}", headers=AUTH).json()
        assert "post-quantum" in got["markdown"]
        patched = client.patch(
            f"/v1/portal/library/{item_id}", json={"status": "read", "tags": ["pqc"]}, headers=AUTH
        ).json()
        assert patched["status"] == "read" and patched["read_at"]
        bulk = client.post(
            "/v1/portal/library/bulk",
            json={"ids": [item_id], "op": "status", "args": {"status": "nope"}},
            headers=AUTH,
        )
        assert bulk.status_code == 422
        counts = client.get("/v1/portal/library/counts", headers=AUTH).json()
        assert counts["tags"] == [{"tag": "pqc", "count": 1}]
        missing = client.get("/v1/portal/library/nope", headers=AUTH)
        assert missing.status_code == 404
        no_audio = client.get(f"/v1/portal/library/{item_id}/audio", headers=AUTH)
        assert no_audio.status_code == 404
        langs = client.get("/v1/portal/library/voices", headers=AUTH).json()
        assert {"code": "it", "name": "Italian", "engines": ["kokoro"]} in langs["languages"]
        assert langs["default"] == "" and langs["summary"] == "auto"
        assert langs["engines"] == ["kokoro"]
        assert {"id": "kokoro:im_nicola", "engine": "kokoro", "name": "im_nicola",
                "languages": ["it"]} in langs["voices"]  # fmt: skip
        assert client.get("/v1/portal/library/languages", headers=AUTH).json() == langs
        bad = client.post(
            f"/v1/portal/library/{item_id}/narrate", json={"lang": "de"}, headers=AUTH
        )
        assert bad.status_code == 422
        off = client.post(
            f"/v1/portal/library/{item_id}/narrate", json={"voice": "xtts:davide"}, headers=AUTH
        )
        assert off.status_code == 422 and "xtts is off" in off.json()["detail"]
        env.cfg.tts.xtts.enabled = True
        with_xtts = client.get("/v1/portal/library/voices", headers=AUTH).json()
        assert with_xtts["engines"] == ["kokoro", "xtts"]
        assert any(v["id"] == "xtts:@Ana Florence" for v in with_xtts["voices"])
        de = next(lang for lang in with_xtts["languages"] if lang["code"] == "de")
        assert de["engines"] == ["xtts"]
        missing_voice = client.post(
            f"/v1/portal/library/{item_id}/narrate", json={"voice": "xtts:nobody"}, headers=AUTH
        )
        assert missing_voice.status_code == 422 and "no voice" in missing_voice.json()["detail"]
        env.cfg.tts.xtts.enabled = False
        gone = client.delete(f"/v1/portal/library/{item_id}", headers=AUTH)
        assert gone.status_code == 409


def test_web_origin_grounds_page_chats(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_server.core import portal_api

    monkeypatch.setattr(
        lp,
        "read_page",
        lambda url, cfg, **k: _read(url, title="Unsaved page", markdown="x " * 30_000),
    )
    text, notes = portal_api._origin_context({"kind": "web", "ref": "https://u.example/a"}, env.cfg)
    assert "not saved in the library" in text and "Title: Unsaved page" in text
    assert "[… cut]" in text and notes == []

    item, _ = library.save(env.cfg, _read())
    text, notes = portal_api._origin_context(
        {"kind": "web", "ref": item["url"], "quote": "Inventory every system"}, env.cfg
    )
    assert "Inventory every system" in text and "saved web article: PQC now" in text
    assert notes == [{"path": item["note_path"], "inline": True}]


def test_night_links_articles_to_subjects(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from pawn_agent.core.emergence import library_night
    from pawn_agent.core.emergence.llm import Budget

    item, _ = library.save(env.cfg, _read())
    library.enrich(env.cfg, item["id"], complete=_fake_model(["pqc"]))
    subjects = [
        {
            "id": "d1",
            "kind": "decision",
            "title": "Stay on X25519",
            "state_md": "",
            "centroid": [1.0, 0.0],
        },
        {
            "id": "t1",
            "kind": "thread",
            "title": "Gardening",
            "state_md": "",
            "centroid": [0.0, 1.0],
        },
    ]
    monkeypatch.setattr(
        library_night.subj, "list_subjects", lambda *a, **k: [dict(s) for s in subjects]
    )
    raised: list[dict] = []
    monkeypatch.setattr(
        library_night.provocations, "add", lambda cfg, **kw: raised.append(kw) or {"id": "p"}
    )
    asked: list[str] = []

    async def ask(cfg: Any, prompt: str, *, budget: Any) -> dict:
        asked.append(prompt)
        return {
            "links": [{"subject": "S1", "relation": "contradicts", "note": "X25519 is called out."}]
        }

    budget = Budget(max_calls=5, max_seconds=60)
    stats = asyncio.run(
        library_night.link_items(env.cfg, budget=budget, embed=lambda _t: [1.0, 0.05], ask=ask)
    )
    assert stats == {"items": 1, "links": 1, "provocations": 1}
    assert "Stay on X25519" in asked[0] and "Gardening" not in asked[0]
    assert raised[0]["kind"] == "library_link" and "cuts against decision" in raised[0]["text"]
    got = library.get_item(env.cfg.db_dsn, item["id"])
    assert got["origin"]["subjects"][0]["relation"] == "contradicts"
    assert "[night] contradicts Stay on X25519" in got["enrich_log"][-1]
    # Already seen: the next night skips it.
    again = asyncio.run(
        library_night.link_items(env.cfg, budget=budget, embed=lambda _t: [1.0, 0.0], ask=ask)
    )
    assert again["items"] == 0

    lines = library.brief_section(env.cfg)
    assert lines[0] == "## From your library"
    assert "|PQC now]]" in lines[1] and "contradicts Stay on X25519" in lines[1]


def test_night_narrates_relevant_and_checks_due(env: SimpleNamespace) -> None:
    from pawn_agent.core.emergence import library_night

    item, _ = library.save(env.cfg, _read())
    library.enrich(env.cfg, item["id"], complete=_fake_model(["pqc"]))
    assert (
        library_night.narrate_relevant(env.cfg, narrate=lambda *a: {"narration_status": "done"})
        == 0
    )
    env.cfg.library.auto_narrate_relevant = True
    calls: list[str] = []
    n = library_night.narrate_relevant(
        env.cfg, narrate=lambda cfg, i: calls.append(i) or {"narration_status": "done"}
    )
    assert n == 1 and calls == [item["id"]]
    checked = library_night.due_checks(env.cfg, check=lambda cfg, ids: {"ok": len(ids)})
    assert checked == {"ok": 1}


def test_library_cli_search_and_read(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.tools.cli import library as cli

    item, _ = library.save(env.cfg, _read())
    library.patch(env.cfg, item["id"], {"tags": ["pqc"]})
    monkeypatch.setattr("pawn_core.knowledge_index.search_chunks", lambda *a, **k: [])
    out = cli.search(env.cfg, "tag:pqc", limit=5)
    assert f"[{item['id']}] PQC now" in out and "#pqc" in out
    assert "No saved articles" in cli.search(env.cfg, "gardening", limit=5)
    text = cli.read(env.cfg, item["id"], max_chars=40)
    assert "Article:" in text and "[… cut" in text


@pytest.mark.parametrize(
    ("title", "text", "status", "missing"),
    [
        ("Page not found", "This page does not exist.", None, True),
        ("404 Not Found", "nginx", None, True),
        ("Error 404", "Sorry.", None, True),
        ("Gone", "x", 410, True),
        ("404: the story of an error code", "word " * 400, None, False),
        ("PQC now", "Short note.", None, False),
        ("Lost and not found", "Short note.", None, False),
    ],
)
def test_library_cli_recognises_error_pages(
    title: str, text: str, status: int | None, missing: bool
) -> None:
    from pawn_agent.tools.cli import library as cli

    assert cli.is_error_page({"title": title, "text": text, "status": status}) is missing


def test_library_cli_does_not_save_an_error_page(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_agent.tools.cli import library as cli

    page = {**_read(), "title": "Page not found", "markdown": "Gone.", "word_count": 1}
    monkeypatch.setattr(lp, "read_page", lambda url, cfg, **k: page)
    with pytest.raises(ValueError, match="nothing was saved"):
        cli.save(env.cfg, page["url"], tags=[], collection="")
    assert library.list_items(env.cfg)["items"] == []


def test_api_save_with_page_html(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """The browser companion sends the rendered page: no fetch, same save."""

    def no_fetch(*_a: Any, **_k: Any) -> dict[str, Any]:
        raise AssertionError("read_page must not run when html is sent")

    monkeypatch.setattr(lp, "read_page", no_fetch)
    para = " ".join(["Inventory every system that relies on elliptic curves today."] * 12)
    html = (
        "<html><head><title>Intranet PQC plan</title>"
        '<link rel="canonical" href="https://intra.example/pqc"></head>'
        f"<body><article><h1>Intranet PQC plan</h1><p>{para}</p><p>{para}</p></article></body></html>"
    )
    with TestClient(api_server.create_app(env.cfg)) as client:
        saved = client.post(
            "/v1/portal/library",
            json={
                "url": "https://intra.example/pqc?utm_source=x",
                "html": html,
                "selection": "elliptic curves",
                "origin": {"kind": "browser"},
            },
            headers=AUTH,
        )
        assert saved.status_code == 200, saved.text
        item = saved.json()["item"]
        assert item["url"] == "https://intra.example/pqc"
        assert item["title"] == "Intranet PQC plan"
        got = client.get(f"/v1/portal/library/{item['id']}", headers=AUTH).json()
        assert "elliptic curves" in got["markdown"]
        bad = client.post(
            "/v1/portal/library", json={"url": "file:///etc/passwd", "html": html}, headers=AUTH
        )
        assert bad.status_code == 422
