"""Reminder drops: parsing "ricordami …", resolving the time, firing once."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from pawn_agent.tools import drops_impl, reminder_time
from pawn_agent.utils.config import ApiSection, CaptureConfig, CoworkerConfig, PortalConfig
from pawn_core.config import VaultConfig
from pawn_core.database import Base, _get_session
from pawn_core.vault import VaultStore, parse_frontmatter
from pawn_server.core import api_server, drops
from pawn_server.core.portal_models import PORTAL_TABLES, PortalDrop
from tests.test_vault_store import FakeS3Client

ROME = ZoneInfo("Europe/Rome")
# Thursday 17 Dec 2026, 14:00 in Rome.
NOW = datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc)
AUTH = {"Authorization": "Bearer tok"}


def _no_model(*_a: Any, **_k: Any) -> str:
    return ""


# ── parsing ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "utterance, when, body",
    [
        (
            "ricordami tra qualche ora che devo chiamare Anna",
            "tra qualche ora",
            "devo chiamare Anna",
        ),
        ("ricordami tra due ore di chiamare Anna", "tra due ore", "chiamare Anna"),
        ("ricordami di chiamare Anna domani alle 9", "domani alle 9", "chiamare Anna"),
        ("ricordami domani alle 9 di mandare la fattura", "domani alle 9", "mandare la fattura"),
        ("ricordami che domani devo portare la macchina", "domani", "devo portare la macchina"),
        ("ricordami di comprare il latte", "", "comprare il latte"),
        ("Ricordami, tra 2 ore, di bere.", "tra 2 ore", "bere"),
        ("hey pawn ricordami tra mezz'ora di girare l'arrosto", "tra mezz'ora", "girare l'arrosto"),
        ("remind me tomorrow at 9 to send the invoice", "tomorrow at 9", "send the invoice"),
        ("remind me to call mom in 20 minutes", "in 20 minutes", "call mom"),
    ],
)
def test_parse_voice_reminder(utterance: str, when: str, body: str) -> None:
    parsed = reminder_time.parse_voice_reminder(utterance)
    assert parsed is not None
    assert (parsed.when_text, parsed.body) == (when, body)


@pytest.mark.parametrize(
    "utterance",
    [
        "ricordami dove ho parcheggiato",
        "ricordami il nome del ristorante",
        "ricordami che cosa ho detto",
        "ricordami di cosa abbiamo parlato",
        "ricordami tra dieci minuti",  # no body: a local timer, not a reminder
        "remind me what we said",
        "che tempo fa domani",
    ],
)
def test_not_a_reminder(utterance: str) -> None:
    assert reminder_time.parse_voice_reminder(utterance) is None


# ── resolving ────────────────────────────────────────────────────────────────


def _resolve(utterance: str, complete: Any = _no_model) -> reminder_time.ResolvedTime:
    parsed = reminder_time.parse_voice_reminder(utterance)
    assert parsed is not None
    return reminder_time.resolve_when(None, parsed, tz=ROME, now=NOW, complete=complete)


@pytest.mark.parametrize(
    "utterance, local",
    [
        ("ricordami tra due ore di chiamare Anna", "2026-12-17 16:00"),
        ("ricordami tra un'ora e mezza di uscire", "2026-12-17 15:30"),
        ("ricordami tra mezz'ora di girare l'arrosto", "2026-12-17 14:30"),
        ("ricordami domani alle 9 di mandare la fattura", "2026-12-18 09:00"),
        ("ricordami alle 5 di chiamare il dentista", "2026-12-17 17:00"),  # 5 → 17:00
        ("ricordami alle 10 e mezza di uscire", "2026-12-17 22:30"),
        ("remind me to call mom in 20 minutes", "2026-12-17 14:20"),
        ("remind me tomorrow at 9am to send the invoice", "2026-12-18 09:00"),
    ],
)
def test_explicit_times_need_no_model(utterance: str, local: str) -> None:
    def boom(*_a: Any, **_k: Any) -> str:
        raise AssertionError("the model must not be asked")

    got = _resolve(utterance, boom)
    assert got.how == "rule" and got.guess is False
    assert got.at.astimezone(ROME).strftime("%Y-%m-%d %H:%M") == local


def test_vague_time_goes_to_the_model() -> None:
    seen: list[str] = []

    def model(_cfg: Any, messages: list[dict], **_k: Any) -> str:
        seen.append(messages[0]["content"])
        return '{"remind_at": "2026-12-17T17:15", "confidence": 0.8}'

    got = _resolve("ricordami tra qualche ora che devo chiamare Anna", model)
    assert got.how == "model" and got.guess is False
    assert got.at.astimezone(ROME).strftime("%H:%M") == "17:15"
    assert "tra qualche ora" in seen[0] and "Europe/Rome" in seen[0]


def test_model_past_time_is_ignored_and_guess_flagged() -> None:
    got = _resolve(
        "ricordami più tardi di stendere",
        lambda *_a, **_k: '{"remind_at": "2026-12-17T08:00"}',
    )
    assert got.how == "fallback" and got.guess is True
    assert got.at == NOW + timedelta(hours=3)


@pytest.mark.parametrize(
    "utterance, local",
    [
        ("ricordami che domani devo portare la macchina", "2026-12-18 09:00"),
        ("ricordami stasera di innaffiare le piante", "2026-12-17 19:00"),
        ("ricordami di comprare il latte", "2026-12-17 17:00"),
    ],
)
def test_fallback_without_model(utterance: str, local: str) -> None:
    got = _resolve(utterance)
    assert got.guess is True
    assert got.at.astimezone(ROME).strftime("%Y-%m-%d %H:%M") == local


def test_ack_says_the_local_time() -> None:
    at = datetime(2026, 12, 17, 16, 30, tzinfo=timezone.utc)
    assert reminder_time.reminder_ack(at, tz=ROME, now=NOW) == "Ok, te lo ricordo oggi alle 17:30."
    tomorrow = at + timedelta(days=1)
    assert (
        reminder_time.reminder_ack(tomorrow, tz=ROME, now=NOW, lang="en")
        == "OK, I'll remind you tomorrow at 17:30."
    )


# ── storing and firing ───────────────────────────────────────────────────────


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'drops.db'}"
    engine = sa.create_engine(dsn)
    Base.metadata.create_all(engine, tables=PORTAL_TABLES)
    engine.dispose()
    cfg = SimpleNamespace(
        api=ApiSection(token="tok", stream_keepalive_seconds=0.05, portal_dir=""),
        api_token="tok",
        api_model_idle_timeout_minutes=10.0,
        db_dsn=dsn,
        vault=VaultConfig(agent_root="Pawn"),
        portal=PortalConfig(),
        coworker=CoworkerConfig(timezone="Europe/Rome"),
        capture=CaptureConfig(),
        vault_watcher=SimpleNamespace(matrix_target="matrix"),
        queue_producers={},
    )
    store = VaultStore(bucket="b", agent_root="Pawn", client=FakeS3Client())
    monkeypatch.setattr("pawn_core.vault_config.vault_store_from_config", lambda _c: store)
    return SimpleNamespace(cfg=cfg, store=store)


def _row(env: SimpleNamespace, drop_id: str) -> PortalDrop:
    with _get_session(env.cfg.db_dsn) as db:
        row = db.get(PortalDrop, drop_id)
        db.expunge(row)
        return row


def _reminder(env: SimpleNamespace, text: str = "chiamare Anna", when: str = "tra due ore") -> dict:
    receipt, _speak = drops_impl.ingest_reminder(
        env.cfg, text, when=when, device="desk", store=env.store, now=NOW, complete=_no_model
    )
    return receipt


def test_ingest_reminder_writes_note_and_due_time(env: SimpleNamespace) -> None:
    receipt, speak = drops_impl.ingest_reminder(
        env.cfg,
        "chiamare Anna",
        when="tra due ore",
        device="desk",
        store=env.store,
        now=NOW,
        complete=_no_model,
    )
    assert speak == "Ok, te lo ricordo oggi alle 16:00."
    assert receipt["remind_at"] == "2026-12-17T15:00:00+00:00"
    row = _row(env, receipt["id"])
    assert (row.remind_state, row.remind_device, row.when_text) == (
        "pending",
        "desk",
        "tra due ore",
    )
    meta, body = parse_frontmatter(env.store.read(receipt["note_key"]))
    assert meta["remind_state"] == "pending"
    assert meta["remind_at"].startswith("2026-12-17T16:00:00+01:00")
    assert "pawn/reminder" in meta["tags"]
    assert body.strip() == "chiamare Anna"


def test_same_text_new_time_is_not_a_duplicate(env: SimpleNamespace) -> None:
    first = _reminder(env)
    again, speak = drops_impl.ingest_reminder(
        env.cfg, "chiamare Anna", when="tra due ore", store=env.store, now=NOW, complete=_no_model
    )
    assert again["duplicate"] is True and again["id"] == first["id"]
    assert speak == "Promemoria già impostato."
    other, _ = drops_impl.ingest_reminder(
        env.cfg,
        "chiamare Anna",
        when="tra cinque ore",
        store=env.store,
        now=NOW,
        complete=_no_model,
    )
    assert other["duplicate"] is False


def test_claim_due_is_once_only(env: SimpleNamespace) -> None:
    receipt = _reminder(env)
    assert drops.claim_due(env.cfg, now=NOW) == []
    later = NOW + timedelta(hours=2, seconds=1)
    assert drops.claim_due(env.cfg, now=later) == [receipt["id"]]
    assert drops.claim_due(env.cfg, now=later) == []
    assert _row(env, receipt["id"]).remind_state == "firing"


def test_delivers_on_the_assistant(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_server.core import device_commands as dc

    receipt = _reminder(env)
    sent: list[tuple[str, dict, str]] = []
    monkeypatch.setattr(drops, "_pick_assistant", lambda _cfg, _row: SimpleNamespace(id="desk"))

    def queue(_dsn: str, tool: str, args: dict, *, device: str, **_k: Any) -> tuple:
        sent.append((tool, args, device))
        return None, "cmd1", None

    monkeypatch.setattr(dc, "queue_command", queue)
    monkeypatch.setattr(dc, "get_command", lambda _dsn, _cid: {"status": "delivered"})
    phone: list[str] = []
    later = NOW + timedelta(hours=2, minutes=1)
    stats = drops.reminders_pass(
        env.cfg, env.store, now=later, sleep=lambda _s: None, phone=lambda *_a, **k: phone.append(k)
    )
    assert stats == {"due": 1, "assistant": 1, "phone": 0, "failed": 0}
    assert phone == []
    assert sent == [("notify", {"title": "Promemoria", "text": "chiamare Anna"}, "desk")]
    row = _row(env, receipt["id"])
    assert row.remind_state == "fired" and row.fired_at is not None
    meta, _ = parse_frontmatter(env.store.read(receipt["note_key"]))
    assert meta["remind_state"] == "fired"


def test_falls_back_to_phone_when_no_assistant_takes_it(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pawn_server.core import device_commands as dc

    receipt = _reminder(env)
    monkeypatch.setattr(drops, "_pick_assistant", lambda _cfg, _row: SimpleNamespace(id="desk"))
    monkeypatch.setattr(dc, "queue_command", lambda *_a, **_k: (None, "cmd1", None))
    monkeypatch.setattr(dc, "get_command", lambda _dsn, _cid: {"status": "pending"})
    withdrawn: list[str] = []
    monkeypatch.setattr(dc, "withdraw_command", lambda _dsn, cid: not withdrawn.append(cid))
    phone: list[dict] = []
    late = NOW + timedelta(hours=3)  # an hour past due
    drops.claim_due(env.cfg, now=late)
    channel = drops.deliver_reminder(
        env.cfg,
        env.store,
        receipt["id"],
        now=late,
        sleep=lambda _s: None,
        phone=lambda _cfg, **k: phone.append(k),
    )
    assert channel == "phone"
    assert withdrawn == ["cmd1"]  # or a reconnecting assistant alerts again
    assert phone[0]["kind"] == "reminder"
    assert phone[0]["text"] == "Promemoria: chiamare Anna (in ritardo)"
    assert _row(env, receipt["id"]).remind_state == "fired"


def test_waits_for_an_assistant_when_no_channel(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _reminder(env)
    monkeypatch.setattr(drops, "_pick_assistant", lambda _cfg, _row: None)
    later = NOW + timedelta(hours=2, minutes=1)
    drops.claim_due(env.cfg, now=later)
    assert drops.deliver_reminder(env.cfg, env.store, receipt["id"], now=later) == ""
    row = _row(env, receipt["id"])
    assert (row.remind_state, row.remind_tries) == ("pending", 0)


def test_phone_failure_retries_then_fails(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    receipt = _reminder(env)
    monkeypatch.setattr(drops, "_pick_assistant", lambda _cfg, _row: None)

    def broken(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("ntfy down")

    later = NOW + timedelta(hours=2, minutes=1)
    for _ in range(drops.REMIND_MAX_TRIES):
        drops.claim_due(env.cfg, now=later)
        drops.deliver_reminder(env.cfg, env.store, receipt["id"], now=later, phone=broken)
    row = _row(env, receipt["id"])
    assert (row.remind_state, row.remind_tries) == ("failed", drops.REMIND_MAX_TRIES)


def test_unreachable_ntfy_is_not_reported_as_fired(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The real ``notify()`` swallows channel errors; the reminder must still retry."""
    import urllib.error

    from pawn_server.core import notify as notify_mod

    receipt = _reminder(env)
    env.cfg.coworker.notify.ntfy_url = "http://ntfy.invalid"
    env.cfg.coworker.notify.topic = "pawn"
    monkeypatch.setattr(drops, "_pick_assistant", lambda _cfg, _row: None)

    def down(*_a: Any, **_k: Any) -> None:
        raise urllib.error.URLError("down")

    monkeypatch.setattr(notify_mod.urllib.request, "urlopen", down)
    later = NOW + timedelta(hours=2, minutes=1)
    for _ in range(drops.REMIND_MAX_TRIES):
        assert drops.reminders_pass(env.cfg, env.store, now=later)["failed"] == 1
    row = _row(env, receipt["id"])
    assert (row.remind_state, row.fired_at) == ("failed", None)


def test_recover_firing_after_crash(env: SimpleNamespace) -> None:
    receipt = _reminder(env)
    drops.claim_due(env.cfg, now=NOW + timedelta(hours=3))
    assert drops.recover_firing(env.cfg) == 1
    assert _row(env, receipt["id"]).remind_state == "pending"


# ── routes ───────────────────────────────────────────────────────────────────


def test_portal_routes_done_snooze_and_list(env: SimpleNamespace) -> None:
    with TestClient(api_server.create_app(env.cfg)) as client:
        res = client.post(
            "/v1/portal/drops",
            json={"text": "rinnovare il dominio", "remind_at": "2099-01-05T09:00"},
            headers=AUTH,
        )
        assert res.status_code == 201, res.text
        drop_id = res.json()["receipt"]["id"]
        assert res.json()["receipt"]["remind_at"] == "2099-01-05T08:00:00+00:00"  # Rome is +1

        listed = client.get("/v1/portal/drops?reminders=true", headers=AUTH).json()
        assert [r["id"] for r in listed["reminders"]] == [drop_id]
        assert listed["reminders"][0]["remind_state"] == "pending"

        snoozed = client.post(
            f"/v1/portal/drops/{drop_id}/snooze", json={"minutes": 90}, headers=AUTH
        ).json()
        assert snoozed["remind_state"] == "pending"
        assert snoozed["remind_at"] < "2099"

        done = client.post(f"/v1/portal/drops/{drop_id}/done", headers=AUTH).json()
        assert done["remind_state"] == "done"
        listed = client.get("/v1/portal/drops?reminders=true", headers=AUTH).json()
        assert listed["reminders"] == []

        cleared = client.patch(
            f"/v1/portal/drops/{drop_id}", json={"remind_at": None}, headers=AUTH
        ).json()
        assert cleared["remind_at"] is None and cleared["remind_state"] is None

        past = client.patch(
            f"/v1/portal/drops/{drop_id}", json={"remind_at": "2001-01-01T09:00"}, headers=AUTH
        )
        assert past.status_code == 400


def test_assistant_route_with_when(env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("pawn_server.core.background_llm.complete_text", _no_model)
    with TestClient(api_server.create_app(env.cfg)) as client:
        res = client.post(
            "/v1/assistants/drops",
            json={"text": "chiamare Anna", "when": "tra due ore", "lang": "it"},
            headers=AUTH,
        )
        assert res.status_code == 201, res.text
        body = res.json()
        assert body["speak"].startswith("Ok, te lo ricordo ")
        assert body["receipt"]["remind_at"]
        plain = client.post(
            "/v1/assistants/drops", json={"text": "comprare il latte"}, headers=AUTH
        ).json()
        assert plain["speak"] == "Annotato." and plain["receipt"]["remind_at"] is None


# ── agent tools and side-chat grounding ──────────────────────────────────────


def test_drops_list_and_note_drop_cli(
    env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from pawn_agent.tools.cli import drops_list, note_drop

    monkeypatch.setattr("pawn_agent.tools.cli.note_drop.load_agent_config", lambda _p: env.cfg)
    monkeypatch.setattr("pawn_agent.tools.cli.drops_list.load_agent_config", lambda _p: env.cfg)
    assert note_drop.main(["--text", "comprare il latte"]) == 0
    assert (
        note_drop.main(["--text", "rinnovare il dominio", "--remind-at", "2099-01-05T09:00"]) == 0
    )
    capsys.readouterr()

    assert drops_list.main(["--query", "latte"]) == 0
    out = capsys.readouterr().out
    assert "comprare il latte" in out and "dominio" not in out

    assert drops_list.main(["--reminders"]) == 0
    out = capsys.readouterr().out
    assert "rinnovare il dominio" in out and "reminder 2099-01-05 09:00 (pending)" in out


def test_side_chat_origin_digest(env: SimpleNamespace) -> None:
    note = drops_impl.ingest_drop(env.cfg, "idea: app per la spesa", store=env.store, now=NOW)
    rem = _reminder(env)
    text, paths = drops.origin_digest(env.cfg, env.store, f"{note['id']},{rem['id']}")
    assert "idea: app per la spesa" in text
    assert "chiamare Anna (reminder 2026-12-17 16:00, pending)" in text
    assert sorted(paths) == sorted([note["note_key"], rem["note_key"]])
    assert drops.origin_digest(env.cfg, env.store, "") == ("", [])
