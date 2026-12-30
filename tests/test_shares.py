"""Public share links: security rules and what each kind exposes (docs/SHARING.md)."""

from __future__ import annotations

from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.utils.config import SharingConfig
from pawn_agent.utils.db import LibraryItem, _get_session
from pawn_server.core import api_server, share_docs, shares
from pawn_server.core.portal_models import PortalMessage, PortalShare
from tests.test_portal_api import AUTH, env  # noqa: F401 - fixture

NOTE = """---
secret_field: FRONTMATTER
---
# Plan

See [[People/Ada|Ada]] and [[Secret/Path]].
<!-- HIDDEN -->
%% ALSO HIDDEN %%

```pawn-block
{"type": "map", "points": [{"lat": 45.1, "lon": 9.1}]}
```
"""


@pytest.fixture
def sh(env: SimpleNamespace, tmp_path: Any) -> SimpleNamespace:  # noqa: F811
    env.cfg.sharing = SharingConfig(enabled=True, public_url="https://pawn.test:4000/")
    env.cfg.agent = SimpleNamespace(sallm=SimpleNamespace(state_dir=str(tmp_path / "state")))
    engine = sa.create_engine(env.cfg.db_dsn)
    LibraryItem.__table__.create(engine, checkfirst=True)
    engine.dispose()
    env.store.write("Pawn/Notes/plan.md", NOTE, skip_guards=True)
    client = TestClient(api_server.create_app(env.cfg))
    return SimpleNamespace(cfg=env.cfg, store=env.store, client=client)


def _make(sh: SimpleNamespace, **body: Any) -> dict:
    body = {"kind": "file", "ref": "Pawn/Notes/plan.md", **body}
    resp = sh.client.post("/v1/portal/shares", headers=AUTH, json=body)
    assert resp.status_code == 201, resp.text
    return resp.json()


def _token(made: dict) -> str:
    return made["path"].split("#", 1)[1]


def _open(sh: SimpleNamespace, made: dict, password: Any = ...) -> Any:
    body = {"token": _token(made), "password": made["password"] if password is ... else password}
    return sh.client.post("/v1/share/open", json=body)


def _edit(sh: SimpleNamespace, share_id: str, **values: Any) -> None:
    with _get_session(sh.cfg.db_dsn) as db:
        row = db.get(PortalShare, share_id)
        for key, value in values.items():
            setattr(row, key, value)


def test_disabled_hides_everything(sh: SimpleNamespace) -> None:
    made = _make(sh)
    sh.cfg.sharing.enabled = False
    assert _open(sh, made).status_code == 404
    resp = sh.client.post(
        "/v1/portal/shares", headers=AUTH, json={"kind": "file", "ref": "Pawn/Notes/plan.md"}
    )
    assert resp.status_code == 404


def test_owner_routes_need_the_token(sh: SimpleNamespace) -> None:
    assert sh.client.get("/v1/portal/shares").status_code == 401


def test_defaults_are_protective(sh: SimpleNamespace) -> None:
    made = _make(sh)
    share = made["share"]
    assert made["password"] and share["has_password"]
    assert share["expires_at"] and share["mode"] == "frozen"
    assert made["link"] == f"https://pawn.test:4000/s#{_token(made)}"
    with _get_session(sh.cfg.db_dsn) as db:
        row = db.get(PortalShare, share["id"])
        stored = f"{row.token_hash} {row.password_hash} {row.snapshot}"
    assert _token(made) not in stored and made["password"] not in stored
    assert _token(made) not in str(sh.client.get("/v1/portal/shares", headers=AUTH).json())


def test_password_gate_and_limits(sh: SimpleNamespace) -> None:
    made = _make(sh)
    resp = _open(sh, made, password=None)
    assert resp.status_code == 403
    assert resp.json()["detail"]["reason"] == "password_required"
    assert "Plan" not in resp.text
    for _ in range(shares.IP_FAILS):
        assert _open(sh, made, password="nope-nope").status_code == 403
    assert _open(sh, made).status_code == 429
    _edit(sh, made["share"]["id"], failed_total=shares.LOCK_AFTER)
    assert _open(sh, made).status_code == 423
    sh.client.patch(f"/v1/portal/shares/{made['share']['id']}", headers=AUTH, json={"unlock": True})
    assert _open(sh, made).status_code == 429  # the per-address pause still holds


def test_unknown_token_is_404_so_scans_get_banned(sh: SimpleNamespace) -> None:
    resp = sh.client.post("/v1/share/open", json={"token": "x" * 43})
    assert resp.status_code == 404


def test_expiry_burn_and_revoke_are_410(sh: SimpleNamespace) -> None:
    made = _make(sh, password_mode="none")
    _edit(sh, made["share"]["id"], expires_at=shares._now() - timedelta(seconds=1))
    assert _open(sh, made).status_code == 410

    burn = _make(sh, password_mode="none", max_opens=1)
    first = _open(sh, burn)
    assert first.status_code == 200 and first.json()["opens_left"] == 0
    assert _open(sh, burn).status_code == 410

    gone = _make(sh, password_mode="none")
    grant = _open(sh, gone).json()["grant"]
    sh.client.delete(f"/v1/portal/shares/{gone['share']['id']}", headers=AUTH)
    assert _open(sh, gone).status_code == 410
    assert sh.client.post("/v1/share/doc", json={"grant": grant}).status_code == 403
    with _get_session(sh.cfg.db_dsn) as db:
        assert db.get(PortalShare, gone["share"]["id"]).snapshot is None


def test_lifetime_limits(sh: SimpleNamespace) -> None:
    for ttl in ("never", "400d", "soon"):
        resp = sh.client.post(
            "/v1/portal/shares",
            headers=AUTH,
            json={"kind": "file", "ref": "Pawn/Notes/plan.md", "ttl": ttl},
        )
        assert resp.status_code == 422, ttl


def test_reissue_and_new_password_cut_off_old_access(sh: SimpleNamespace) -> None:
    made = _make(sh)
    share_id = made["share"]["id"]
    grant = _open(sh, made).json()["grant"]
    again = sh.client.post(f"/v1/portal/shares/{share_id}/reissue", headers=AUTH).json()
    assert _open(sh, made).status_code == 404
    assert sh.client.post("/v1/share/doc", json={"grant": grant}).status_code == 403
    assert _open(sh, {**again, "password": made["password"]}).status_code == 200


def test_file_share_leaks_nothing_hidden(sh: SimpleNamespace) -> None:
    made = _make(sh)
    body = _open(sh, made).text
    for hidden in ("FRONTMATTER", "HIDDEN", "Secret/Path", "People/", "45.1", "Pawn/Notes"):
        assert hidden not in body, hidden
    assert "Ada" in body and "live block not shared" in body


def test_frozen_does_not_move_live_does(sh: SimpleNamespace) -> None:
    frozen = _make(sh)
    live = _make(sh, mode="live")
    sh.store.write("Pawn/Notes/plan.md", "# Plan\nLATER", skip_guards=True)
    assert "LATER" not in _open(sh, frozen).text
    opened = _open(sh, live).json()
    assert "LATER" in str(opened["doc"])
    sh.store.write("Pawn/Notes/plan.md", "# Plan\nLATEST", skip_guards=True)
    fresh = sh.client.post("/v1/share/doc", json={"grant": opened["grant"]}).json()
    assert "LATEST" in str(fresh["doc"]) and fresh["grant"] == opened["grant"]


def test_deleting_the_source_kills_the_link(sh: SimpleNamespace) -> None:
    by_portal = _make(sh)
    sh.client.delete("/v1/portal/files", headers=AUTH, params={"key": "Pawn/Notes/plan.md"})
    assert _open(sh, by_portal).status_code == 410

    sh.store.write("Pawn/Notes/other.md", "x", skip_guards=True)
    outside = _make(sh, ref="Pawn/Notes/other.md")
    sh.store.delete("Pawn/Notes/other.md")  # e.g. from Obsidian
    assert _open(sh, outside).status_code == 410


def test_hidden_and_unsupported_files(sh: SimpleNamespace) -> None:
    sh.store.write("Pawn/Notes/a.zip", "PK", skip_guards=True)
    for ref in (".obsidian/app.json", "Pawn/Notes/a.zip"):
        resp = sh.client.post("/v1/portal/shares", headers=AUTH, json={"kind": "file", "ref": ref})
        assert resp.status_code == 422, ref


def test_assets_are_signed_and_frozen(sh: SimpleNamespace) -> None:
    sh.store.write_bytes("Pawn/Notes/p.png", b"\x89PNG-bytes", content_type="image/png")
    made = _make(sh, ref="Pawn/Notes/p.png")
    sh.store.write_bytes("Pawn/Notes/p.png", b"changed", content_type="image/png")
    doc = _open(sh, made).json()["doc"]
    asset = doc["assets"][0]
    assert "src" not in asset and "Pawn/Notes" not in str(doc)
    resp = sh.client.get(asset["url"])
    assert resp.content == b"\x89PNG-bytes"
    assert resp.headers["x-content-type-options"] == "nosniff"
    part = sh.client.get(asset["url"], headers={"Range": "bytes=1-3"})
    assert part.status_code == 206 and part.content == b"PNG"
    assert sh.client.get(asset["url"][:-2] + "00").status_code == 403
    folder = shares.shares_dir(sh.cfg) / made["share"]["id"]
    assert folder.is_dir()
    sh.client.delete(f"/v1/portal/shares/{made['share']['id']}", headers=AUTH)
    assert not folder.exists()
    assert sh.client.get(asset["url"]).status_code in (403, 410)


def test_chat_share_keeps_context_and_archive_private(sh: SimpleNamespace) -> None:
    chat = sh.client.post("/v1/portal/chats", headers=AUTH, json={"title": "Talk"}).json()
    now = shares._now()
    with _get_session(sh.cfg.db_dsn) as db:
        for seq, (role, content, extra) in enumerate(
            [
                ("user", "old ARCHIVED", {"archived_at": now}),
                ("user", "hello", {"context": {"injected": "CONTEXT-SECRET"}}),
                ("assistant", "[tool] TRAIL run\n\nthe reply", {"model": "p@MODEL"}),
            ]
        ):
            db.add(
                PortalMessage(
                    id=f"m{seq}",
                    chat_id=chat["id"],
                    seq=seq,
                    role=role,
                    content=content,
                    created_at=now,
                    **extra,
                )
            )
    made = _make(sh, kind="chat", ref=chat["id"])
    body = _open(sh, made).text
    for hidden in ("ARCHIVED", "CONTEXT-SECRET", "TRAIL", "MODEL", chat["id"]):
        assert hidden not in body, hidden
    assert "the reply" in body and "hello" in body
    sh.client.delete(f"/v1/portal/chats/{chat['id']}", headers=AUTH)
    assert _open(sh, made).status_code == 410


def test_library_share_leaves_notes_out(sh: SimpleNamespace, monkeypatch: Any) -> None:
    item = {
        "title": "An article",
        "source_url": "https://example.com/a",
        "summary": "short",
        "why": "GOALS",
        "notes": "PRIVATE-NOTES",
        "tags": ["SECRET-TAG"],
        "markdown": "body",
    }
    monkeypatch.setattr("pawn_server.core.library.read_note", lambda *a, **k: item)
    out = str(share_docs.build(sh.cfg, "library", "i1"))
    assert "body" in out and "short" in out
    for hidden in ("GOALS", "PRIVATE-NOTES", "SECRET-TAG"):
        assert hidden not in out


def test_library_share_leaves_annotations_and_ink_out(sh: SimpleNamespace, monkeypatch: Any) -> None:
    """Notes from the e-reader sit on the article's URL; a share never looks there."""
    from pawn_core.database import _get_session
    from pawn_server.core.portal_models import AnnotationInk, PortalAnnotation

    url = "https://example.com/a"
    with _get_session(sh.cfg.db_dsn) as db:
        db.add(
            PortalAnnotation(
                id="a1", target_kind="web", target_ref=url, body_md="MARGIN-NOTE",
                anchor={"exact": "body"}, tags=["MARGIN-TAG"],
            )
        )  # fmt: skip
        db.add(
            AnnotationInk(
                annotation_id="a1", state="done", tries=0, answer_state="done",
                transcript="INK-TEXT", answer_md="MARGIN-ANSWER",
                strokes={"w": 1, "h": 1, "strokes": [[1, 1, 1]]},
            )
        )  # fmt: skip
    item = {"title": "An article", "source_url": url, "url": url, "markdown": "body"}
    monkeypatch.setattr("pawn_server.core.library.read_note", lambda *a, **k: item)
    out = str(share_docs.build(sh.cfg, "library", "i1"))
    for hidden in ("MARGIN", "INK-TEXT", "strokes"):
        assert hidden not in out


def test_session_share_can_hide_names(sh: SimpleNamespace, monkeypatch: Any) -> None:
    transcript = {
        "speakers": [{"label": "SPEAKER_00", "name": "Ada", "speaker_id": "sp-ID"}],
        "turns": [{"label": "SPEAKER_00", "start": 1.0, "segments": [{"text": "hi"}]}],
        "captures": [{"text": "SCREEN"}],
    }
    monkeypatch.setattr("pawn_agent.core.session_lifecycle.trashed_ids", lambda _d: set())
    monkeypatch.setattr(
        "pawn_server.core.sessions_api.session_transcript", lambda *a, **k: transcript
    )
    monkeypatch.setattr(
        "pawn_server.core.sessions_api.get_session", lambda *a, **k: {"title": "Weekly"}
    )
    named = share_docs.build(sh.cfg, "session", "s1")
    assert named["turns"] == [{"speaker": "Ada", "start": 1.0, "text": "hi"}]
    assert "sp-ID" not in str(named) and "SCREEN" not in str(named)
    hidden = share_docs.build(sh.cfg, "session", "s1", {"anonymize": True})
    assert hidden["turns"][0]["speaker"] == "Speaker 1" and "Ada" not in str(hidden)


def test_preview_warns_about_credentials(sh: SimpleNamespace) -> None:
    sh.store.write("Pawn/Notes/k.md", "password: hunter2hunter2", skip_guards=True)
    resp = sh.client.post(
        "/v1/portal/shares/preview", headers=AUTH, json={"kind": "file", "ref": "Pawn/Notes/k.md"}
    )
    assert resp.json()["warnings"]


def test_purge_forgets_expired_content(sh: SimpleNamespace) -> None:
    made = _make(sh)
    assert shares.purge(sh.cfg, now=shares._now() + timedelta(days=8)) == 1
    with _get_session(sh.cfg.db_dsn) as db:
        assert db.get(PortalShare, made["share"]["id"]).snapshot is None


@pytest.mark.parametrize(
    "key",
    [
        "Pawn/About me.md",
        "Pawn/about me.md",
        "Pawn/Reviews/about-me-draft.md",
        "Pawn/Self.md",
        "Pawn/Self/2026-12.md",
    ],
)
def test_private_notes_are_never_shared(sh: SimpleNamespace, key: str) -> None:
    from pawn_core.vault import owner_writes

    with owner_writes():
        sh.store.write(key, "# x\n\nPRIVATE\n", skip_guards=True)
    resp = sh.client.post("/v1/portal/shares", headers=AUTH, json={"kind": "file", "ref": key})
    assert resp.status_code >= 400 and "PRIVATE" not in resp.text


def test_chat_share_leaves_out_what_pawn_learned(sh: SimpleNamespace) -> None:
    chat = sh.client.post("/v1/portal/chats", headers=AUTH, json={"title": "Chat"}).json()
    with _get_session(sh.cfg.db_dsn) as db:
        db.add(
            PortalMessage(
                id="learned-1", chat_id=chat["id"], seq=0, role="assistant", content="hello",
                context={"learned": [{"id": "x", "text": "PRIVATE FACT"}]},
            )  # fmt: skip
        )
    made = _make(sh, kind="chat", ref=chat["id"])
    page = _open(sh, made)
    assert page.status_code == 200 and "hello" in page.text and "PRIVATE FACT" not in page.text
