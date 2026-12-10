"""Server browser (docs/BROWSE.md): browse_read contract, CRX keying, worker, CliTool."""

from __future__ import annotations

import base64
import io
import json
import stat
import struct
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import sqlalchemy as sa

from pawn_agent.utils.config import BrowseConfig, BrowseServerConfig, DevicesConfig
from pawn_agent.utils.db import Device, DeviceCommand, PhoneEvent
from pawn_core.database import Base
from pawn_server.core import device_commands, devices
from pawn_server.core.browser import commands as browse_commands
from pawn_server.core.browser import crx, install, worker
from pawn_server.core.browser.paths import EXTENSION_ID, BrowserPaths
from pawn_server.core.browser.runtime import BrowseError, parse_output
from pawn_server.core.device_commands import CommandError, validate_args

# ── browse_read args ──────────────────────────────────────────────────────


def test_open_normalises_url_and_always_allows_its_host() -> None:
    clean = validate_args(
        "browse_read", {"op": "open", "url": "example.com/a", "allowed_origins": "cdn.example.org"}
    )
    assert clean == {
        "op": "open",
        "url": "https://example.com/a",
        "allowed_origins": ["example.com", "cdn.example.org"],
        "text": True,
    }
    assert (
        validate_args("browse_read", {"op": "open", "url": "https://x.io", "text": False})["text"]
        is False
    )
    assert validate_args("browse_read", {"op": "open", "url": "localhost:8080/x"})["url"] == (
        "https://localhost:8080/x"
    )


@pytest.mark.parametrize(
    "args, message",
    [
        ({"op": "open"}, "url is required"),
        ({"op": "open", "url": "file:///etc/passwd"}, r"http\(s\)"),
        ({"op": "open", "url": "javascript:alert(1)"}, r"http\(s\)"),
        ({"op": "open", "url": "mailto:a@b.c"}, r"http\(s\)"),
        ({"op": "text"}, "tab id"),
        ({"op": "drive"}, "op must be"),
        ({"op": "open", "url": "https://x.io", "cookies": 1}, "Unexpected"),
        ({"op": "text", "tab": "1", "max_chars": 10**7}, "max_chars"),
        ({"op": "open", "url": "https://x.io", "allowed_origins": ["a b"]}, "Bad allowed origin"),
    ],
)
def test_bad_browse_args(args: dict, message: str) -> None:
    with pytest.raises(CommandError, match=message):
        validate_args("browse_read", args)


# ── CRX keying ────────────────────────────────────────────────────────────


def _varint(n: int) -> bytes:
    out = b""
    while True:
        byte = n & 0x7F
        n >>= 7
        out += bytes([byte | (0x80 if n else 0)])
        if not n:
            return out


def _field(number: int, payload: bytes) -> bytes:
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def _make_crx(keys: list[bytes], files: dict[str, str]) -> bytes:
    header = b"".join(_field(2, _field(1, key) + _field(2, b"sig")) for key in keys)
    header += b"\x10\x01"  # a varint field, skipped
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return b"Cr24" + struct.pack("<I", 3) + struct.pack("<I", len(header)) + header + buf.getvalue()


def test_unpack_with_key_gives_the_wanted_id(tmp_path: Path) -> None:
    dev_key, store_key = b"developer-key", b"web-store-key"
    manifest = {"name": "X", "version": "1.2", "update_url": "https://u"}
    path = tmp_path / "x.crx"
    path.write_bytes(
        _make_crx(
            [dev_key, store_key], {"manifest.json": json.dumps(manifest), "_metadata/v.json": "{}"}
        )
    )
    dest = tmp_path / "ext"
    assert crx.unpack_with_key(path, dest, crx.extension_id(store_key)) == "1.2"
    written = json.loads((dest / "manifest.json").read_text())
    assert base64.b64decode(written["key"]) == store_key
    assert "update_url" not in written
    assert not (dest / "_metadata").exists()
    with pytest.raises(crx.CrxError, match="no key"):
        crx.unpack_with_key(path, dest, "a" * 32)


def test_crx_rejects_other_formats(tmp_path: Path) -> None:
    with pytest.raises(crx.CrxError):
        crx.split_crx(b"PK\x03\x04")
    with pytest.raises(crx.CrxError, match="CRX3"):
        crx.split_crx(b"Cr24" + struct.pack("<I", 2) + b"\0" * 8)


def test_extract_zip_keeps_exec_bit(tmp_path: Path) -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        info = zipfile.ZipInfo("chrome-linux64/chrome")
        info.external_attr = (0o755 | stat.S_IFREG) << 16
        archive.writestr(info, "#!/bin/sh\n")
    install.extract_zip(buf.getvalue(), tmp_path)
    assert (tmp_path / "chrome-linux64" / "chrome").stat().st_mode & 0o111


def test_parse_output() -> None:
    assert parse_output('[{"a": 1}]\n\nPage: 1 navigation') == [{"a": 1}]
    assert parse_output('{\n "tab": 5\n}') == {"tab": 5}
    assert parse_output('tab: 474331364\n\n{"text": "hi"}\n\nPage: 1 navigation') == {"text": "hi"}
    assert parse_output('- link "x" [ref=e1]') == '- link "x" [ref=e1]'
    assert parse_output("") is None


# ── Running browse_read against a fake Browse ─────────────────────────────


class FakeBrowse:
    def __init__(self, text: str = "Hello\n\n\n\nworld", fail: BrowseError | None = None) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.text = text
        self.fail = fail

    def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
        self.calls.append((tool, args))
        if self.fail:
            raise self.fail
        if tool == "navigate":
            return {
                "tab": 42,
                "url": args.get("url", "https://example.com/"),
                "title": "Example",
                "status": 200,
            }
        if tool == "execute":
            return {"title": "Example", "url": "https://example.com/", "text": self.text}
        if tool == "snapshot":
            return '- heading "Example"\n- link "More" [ref=e1]'
        return {"closed": True}


def test_open_is_read_only_and_limited_to_origins() -> None:
    browse = FakeBrowse()
    args = validate_args(
        "browse_read", {"op": "open", "url": "https://example.com/", "max_chars": 8}
    )
    result = browse_commands.run_browse_read(browse, args)
    tool, nav = browse.calls[0]
    assert tool == "navigate" and nav["readOnly"] is True
    assert nav["allowedOrigins"] == ["example.com"] and nav["group"] == "pawn"
    assert browse.calls[1][0] == "execute" and browse.calls[1][1]["tab"] == 42
    assert result["tab"] == "42"
    assert result["text"] == "Hello\n\nw" and result["truncated"] and result["chars"] == 12


def test_failed_open_closes_the_tab_it_left() -> None:
    class Failing(FakeBrowse):
        def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
            self.calls.append((tool, args))
            if tool == "navigate":
                raise BrowseError("Opened tab 99, but loading https://x.invalid/ failed")
            return {}

    browse = Failing()
    with pytest.raises(BrowseError):
        browse_commands.run_browse_read(browse, {"op": "open", "url": "https://x.invalid/"})
    assert browse.calls[-1] == ("tabs", {"action": "close", "tab": 99})


def test_snapshot_and_close() -> None:
    browse = FakeBrowse()
    snap = browse_commands.run_browse_read(browse, {"op": "snapshot", "tab": "42"})
    assert "ref=e1" in snap["text"] and browse.calls[-1] == ("snapshot", {"tab": 42})
    browse_commands.run_browse_read(browse, {"op": "close", "tab": "42"})
    assert browse.calls[-1] == ("tabs", {"action": "close", "tab": 42})


def test_describe_browse() -> None:
    ok = {
        "tool": "browse_read",
        "status": "ok",
        "device": "server",
        "args": {"op": "open"},
        "result": {
            "op": "open",
            "tab": "42",
            "title": "Ex",
            "url": "https://e/",
            "text": "abc",
            "chars": 10,
            "truncated": True,
            "challenge": True,
        },
    }
    text = device_commands.describe(ok)
    assert "Page: Ex" in text and "Tab: 42" in text and "abc" in text
    assert "cut at 3 of 10" in text and "bot check" in text
    err = {
        **ok,
        "status": "error",
        "result": {"op": "open", "code": "needs_human", "message": "login wall"},
    }
    assert "Only a person" in device_commands.describe(err)
    assert "did not answer" in device_commands.describe({**ok, "status": "expired", "result": None})


# ── Worker against SQLite ─────────────────────────────────────────────────


@pytest.fixture
def cfg(tmp_path: Path) -> SimpleNamespace:
    dsn = f"sqlite:///{tmp_path / 'b.db'}"
    engine = sa.create_engine(dsn)
    with engine.begin() as conn:
        conn.execute(
            sa.text("CREATE TABLE knowledge_chunks (id TEXT PRIMARY KEY, source_ref TEXT)")
        )
    Base.metadata.create_all(
        engine, tables=[Device.__table__, DeviceCommand.__table__, PhoneEvent.__table__]
    )
    engine.dispose()
    return SimpleNamespace(
        db_dsn=dsn,
        browse=BrowseConfig(
            command_timeout_s=5, server=BrowseServerConfig(dir=str(tmp_path / "browser"))
        ),
        devices=DevicesConfig(),
    )


def test_ensure_device_registers_once(cfg: SimpleNamespace) -> None:
    paths = BrowserPaths.from_cfg(cfg)
    first = worker.ensure_device(cfg, paths)
    assert worker.ensure_device(cfg, paths) == first
    view = devices.get_device(cfg.db_dsn, first)
    assert view["name"] == "server" and view["kind"] == "desktop"
    assert view["capabilities"] == ["browse_read", "browse_act", "browse_run", "browse_flow", "browse_demonstrate"]
    cfg.browse.server.act = False
    worker.ensure_device(cfg, paths)
    assert devices.get_device(cfg.db_dsn, first)["capabilities"] == ["browse_read", "browse_run"]
    cfg.browse.server.act = True
    devices.delete_device(cfg.db_dsn, first)
    assert worker.ensure_device(cfg, paths) != first


def _serve_once(cfg: SimpleNamespace, device_id: str, browse: Any) -> threading.Thread:
    def loop() -> None:
        for _ in range(200):
            cmds = device_commands.take_pending(cfg.db_dsn, device_id)
            for cmd in cmds:
                worker.handle_command(cfg, browse, device_id, cmd)
            if cmds:
                return
            time.sleep(0.02)

    thread = threading.Thread(target=loop)
    thread.start()
    return thread


def test_round_trip_through_the_device_queue(cfg: SimpleNamespace) -> None:
    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg))
    thread = _serve_once(cfg, device_id, FakeBrowse())
    view = device_commands.run_command(
        cfg.db_dsn,
        "browse_read",
        {"op": "open", "url": "example.com"},
        device="server",
        timeout_s=5,
        poll_s=0.02,
    )
    thread.join()
    assert view["status"] == "ok" and view["result"]["tab"] == "42"
    assert "Hello" in device_commands.describe(view)


def test_browse_errors_are_reported(cfg: SimpleNamespace) -> None:
    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg))
    thread = _serve_once(
        cfg, device_id, FakeBrowse(fail=BrowseError("handoff timed out", code="needs_human"))
    )
    view = device_commands.run_command(
        cfg.db_dsn,
        "browse_read",
        {"op": "text", "tab": "7"},
        device="server",
        timeout_s=5,
        poll_s=0.02,
    )
    thread.join()
    assert view["status"] == "error"
    assert (
        view["result"]["code"] == "needs_human" and view["result"]["message"] == "handoff timed out"
    )


def test_large_page_fits_but_oversized_result_becomes_an_error(
    cfg: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    # The real limit leaves room for the reader's HTML; test the guard at 200 kB.
    spec = dataclasses.replace(device_commands.TOOLS["browse_read"], result_max=200_000)
    monkeypatch.setitem(device_commands.TOOLS, "browse_read", spec)
    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg))
    thread = _serve_once(cfg, device_id, FakeBrowse(text="x" * 300_000))
    view = device_commands.run_command(
        cfg.db_dsn,
        "browse_read",
        {"op": "text", "tab": "7", "max_chars": 100_000},
        device="server",
        timeout_s=5,
        poll_s=0.02,
    )
    thread.join()
    assert view["status"] == "ok" and len(view["result"]["text"]) == 100_000
    # Non-ASCII text grows 6x as JSON escapes: past the 200 kB result limit.
    thread = _serve_once(cfg, device_id, FakeBrowse(text="\u00e9" * 300_000))
    view = device_commands.run_command(
        cfg.db_dsn,
        "browse_read",
        {"op": "text", "tab": "7", "max_chars": 100_000},
        device="server",
        timeout_s=5,
        poll_s=0.02,
    )
    thread.join()
    assert view["status"] == "error" and view["result"]["code"] == "too_large"


def test_phone_tools_keep_their_small_limit(cfg: SimpleNamespace) -> None:
    reg = devices.register_device(cfg.db_dsn, "Pixel")
    devices.update_device(
        cfg.db_dsn,
        reg["device_id"],
        capabilities=["status_now"],
        unifiedpush_endpoint="https://up/1",
    )
    _, cid, _ = device_commands.queue_command(
        cfg.db_dsn, "status_now", device="Pixel", push=lambda _: None
    )
    with pytest.raises(CommandError, match="too large"):
        device_commands.post_result(
            cfg.db_dsn, reg["device_id"], cid, status="ok", result={"x": "y" * 30_000}
        )


def test_paths_report_what_setup_is_missing(cfg: SimpleNamespace) -> None:
    paths = BrowserPaths.from_cfg(cfg)
    assert paths.missing() == "Browse is not installed"
    for path in (paths.browse_bin, paths.chrome_bin, paths.extension / "manifest.json"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    assert paths.missing() == "the browser is not paired with the relay"
    paths.write_state(paired=True)
    assert paths.missing() is None
    assert len(EXTENSION_ID) == 32


# ── CliTool ───────────────────────────────────────────────────────────────


def test_cli_tool_builds_the_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    from pawn_agent.tools.cli import browser_read

    seen: dict[str, Any] = {}

    def fake_run(dsn: str, tool: str, args: dict, **kw: Any) -> dict:
        seen.update(tool=tool, args=args, **kw)
        return {
            "tool": tool,
            "status": "ok",
            "args": args,
            "device": "server",
            "result": {
                "op": "open",
                "tab": "1",
                "title": "T",
                "url": "https://a.io/",
                "text": "body",
            },
        }

    monkeypatch.setattr(device_commands, "run_command", fake_run)
    monkeypatch.setattr(
        browser_read,
        "load_agent_config",
        lambda _: SimpleNamespace(
            db_dsn="sqlite://", browse=BrowseConfig(), devices=DevicesConfig()
        ),
    )
    assert browser_read.main(["open", "--url", "a.io", "--allow", "b.io, c.io"]) == 0
    assert seen["args"] == {"op": "open", "url": "a.io", "allowed_origins": ["b.io", "c.io"]}
    assert seen["device"] == "server"
    assert "body" in capsys.readouterr().out
    assert browser_read.main(["text", "--tab", "1", "--snapshot"]) == 0
    assert seen["args"] == {"op": "snapshot", "tab": "1"}
    assert browser_read.main(["close"]) == 1


# ── browse_act ────────────────────────────────────────────────────────────


def test_browse_act_args() -> None:
    assert validate_args("browse_act", {"op": "open", "url": "shop.example"}) == {
        "op": "open",
        "after": "snapshot",
        "url": "https://shop.example",
        "allowed_origins": ["shop.example"],
    }
    assert validate_args("browse_act", {"op": "click", "tab": "4", "target": "e12"}) == {
        "op": "click",
        "tab": "4",
        "after": "snapshot",
        "ref": "e12",
    }
    fill = validate_args(
        "browse_act",
        {"op": "fill", "tab": "4", "target": "input[name=q]", "value": "tv", "submit": True},
    )
    assert fill["selector"] == "input[name=q]" and fill["submit"] is True
    assert validate_args("browse_act", {"op": "scroll", "tab": "4"})["to"] == "down"
    assert validate_args("browse_act", {"op": "wait", "tab": "4", "after": "text"})["ms"] == 2000


@pytest.mark.parametrize(
    "tool, args",
    [
        ("browse_read", {"op": "open", "url": "a.io", "allowed_origins": "b.io"}),
        ("browse_read", {"op": "text", "tab": "4", "max_chars": 50}),
        ("browse_act", {"op": "open", "url": "a.io", "after": "none"}),
        ("browse_act", {"op": "click", "tab": "4", "target": "e3"}),
        ("browse_act", {"op": "fill", "tab": "4", "target": "#q", "value": "x", "submit": True}),
        ("browse_act", {"op": "type", "tab": "4", "text": "hi"}),
        ("browse_act", {"op": "press", "tab": "4", "key": "Enter", "target": "e1"}),
        ("browse_act", {"op": "select", "tab": "4", "target": "e2", "value": "B"}),
        ("browse_act", {"op": "scroll", "tab": "4", "to": "top"}),
        ("browse_act", {"op": "goto", "tab": "4", "url": "a.io/2"}),
        ("browse_act", {"op": "wait", "tab": "4", "text": "Done", "ms": 3000}),
    ],
)
def test_validation_accepts_its_own_output(tool: str, args: dict) -> None:
    """The worker validates stored (already clean) args a second time."""
    once = validate_args(tool, args)
    assert validate_args(tool, once) == once


@pytest.mark.parametrize(
    "args, message",
    [
        ({"op": "click", "tab": "4"}, "needs a target"),
        ({"op": "fill", "tab": "4", "target": "e1"}, "needs value"),
        ({"op": "press", "tab": "4"}, "needs key"),
        ({"op": "goto", "tab": "4", "url": "javascript:x()"}, r"http\(s\)"),
        ({"op": "scroll", "tab": "4", "to": "left"}, "to must be"),
        ({"op": "click", "tab": "4", "target": "e1", "after": "video"}, "after must be"),
        ({"op": "wait", "tab": "4", "ms": 60000}, "ms must be"),
        ({"op": "eval", "tab": "4"}, "op must be"),
        ({"op": "click", "tab": "4", "target": "e1", "code": "x"}, "Unexpected"),
    ],
)
def test_bad_browse_act_args(args: dict, message: str) -> None:
    with pytest.raises(CommandError, match=message):
        validate_args("browse_act", args)


def test_act_open_accepts_input_and_actions_map_to_browse_tools() -> None:
    browse = FakeBrowse()
    opened = browse_commands.run_browse_act(
        browse, validate_args("browse_act", {"op": "open", "url": "https://shop.example/"})
    )
    assert browse.calls[0][1]["readOnly"] is False
    assert browse.calls[1] == ("snapshot", {"tab": 42, "interactive": True})
    assert opened["tab"] == "42" and opened["outline"] and "ref=e1" in opened["text"]

    browse.calls.clear()
    args = validate_args(
        "browse_act",
        {"op": "fill", "tab": "42", "target": "e5", "value": "tv", "submit": True, "after": "text"},
    )
    result = browse_commands.run_browse_act(browse, args)
    tool, sent = browse.calls[0]
    assert tool == "fill" and sent["ref"] == "e5" and sent["value"] == "tv" and sent["submit"]
    assert browse.calls[1][0] == "execute" and result["text"].startswith("Hello")

    browse.calls.clear()
    browse_commands.run_browse_act(
        browse,
        validate_args("browse_act", {"op": "scroll", "tab": "42", "to": "up", "after": "none"}),
    )
    assert browse.calls == [("scroll", {"tab": 42, "timeout": 20000, "deltaY": -800})]
    browse.calls.clear()
    browse_commands.run_browse_act(
        browse, validate_args("browse_act", {"op": "back", "tab": "42", "after": "none"})
    )
    assert browse.calls[0][1]["action"] == "back"


def test_describe_act_points_to_browser_act() -> None:
    view = {
        "tool": "browse_act",
        "status": "ok",
        "args": {"op": "click"},
        "result": {
            "op": "click",
            "tab": "42",
            "done": {"clicked": True},
            "outline": True,
            "text": '- button "Next" [ref=e9]',
            "chars": 24,
            "truncated": False,
        },
    }
    text = device_commands.describe(view)
    assert "pass --tab 42 to browser_act" in text and "Did: click" in text
    assert "Outline (refs like e12 are targets)" in text


def test_browser_act_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.tools.cli import browser_act, browser_read

    seen: dict[str, Any] = {}

    def fake_run(dsn: str, tool: str, args: dict, **kw: Any) -> dict:
        seen.update(tool=tool, args=args)
        return {
            "tool": tool,
            "status": "ok",
            "args": args,
            "result": {"op": args["op"], "tab": "1"},
        }

    monkeypatch.setattr(device_commands, "run_command", fake_run)
    fake_cfg = lambda _: SimpleNamespace(  # noqa: E731
        db_dsn="sqlite://", browse=BrowseConfig(), devices=DevicesConfig()
    )
    monkeypatch.setattr(browser_act, "load_agent_config", fake_cfg)
    monkeypatch.setattr(browser_read, "load_agent_config", fake_cfg)
    assert browser_act.main(["--tab", "1", "--fill", "e5", "--value", "tv", "--submit"]) == 0
    assert seen == {
        "tool": "browse_act",
        "args": {
            "op": "fill",
            "tab": "1",
            "after": "snapshot",
            "target": "e5",
            "value": "tv",
            "submit": True,
        },
    }
    assert browser_act.main(["--tab", "1", "--press", "Enter", "--target", "e5"]) == 0
    assert seen["args"]["key"] == "Enter" and seen["args"]["target"] == "e5"
    assert browser_act.main(["--tab", "1", "--click", "e1", "--back"]) == 1
    assert browser_act.main(["--tab", "1", "--fill", "e1"]) == 1
    assert browser_read.main(["open", "--url", "a.io", "--interactive"]) == 0
    assert seen == {
        "tool": "browse_act",
        "args": {"op": "open", "url": "a.io", "after": "snapshot"},
    }


# ── research ──────────────────────────────────────────────────────────────


def test_split_research_request() -> None:
    from pawn_server.core.research import split_request

    assert split_request("new CVEs for nginx") == ("new CVEs for nginx", None)
    assert split_request("https://a.io/x what changed?") == ("what changed?", "https://a.io/x")
    question, url = split_request("nvd.nist.gov")
    assert url == "https://nvd.nist.gov" and question.startswith("Read this page")


def test_research_note_path_and_render() -> None:
    from datetime import datetime

    from pawn_core.config import VaultConfig
    from pawn_server.core.research import note_path_for, render_note

    cfg = SimpleNamespace(vault=VaultConfig(agent_root="Pawn"))
    when = datetime(2026, 12, 3, 9, 0)
    assert (
        note_path_for(cfg, 'What is "x/y": a?', None, when)
        == "Pawn/Reads/2026-12-03 What is x y a.md"
    )
    long_q = (
        "what is the latest stable nginx version, when was it released, and which security fixes"
    )
    assert note_path_for(cfg, long_q, None, when) == (
        "Pawn/Reads/2026-12-03 what is the latest stable nginx version, "
        "when was it released, and which.md"
    )
    assert note_path_for(cfg, "Read this page and brief me.", "https://nvd.nist.gov/a", when) == (
        "Pawn/Reads/2026-12-03 nvd.nist.gov.md"
    )
    note = render_note(
        question='say "hi"',
        url=None,
        body="## Summary\nok",
        pages=["https://a.io/"],
        job_id="j",
        created=when,
        model=None,
    )
    assert 'question: "say \\"hi\\""' in note
    assert note.index("## Summary") < note.index("## Pages opened") and "- https://a.io/" in note


def test_pages_opened_lists_successful_opens_in_window(cfg: SimpleNamespace) -> None:
    from datetime import datetime, timedelta, timezone

    from pawn_server.core.research import pages_opened

    device_id = worker.ensure_device(cfg, BrowserPaths.from_cfg(cfg))
    for args, landed, status in (
        ({"op": "open", "url": "https://a.io/"}, "https://a.io/", "ok"),
        ({"op": "open", "url": "https://b.io/"}, "https://b.io/", "error"),
        ({"op": "goto", "url": "https://a.io/2", "tab": "1"}, "https://a.io/2", "ok"),
        ({"op": "open", "url": "https://a.io/"}, "https://a.io/", "ok"),
        ({"op": "click", "target": "e4", "tab": "1"}, "https://a.io/3", "ok"),
    ):
        _, cid, _ = device_commands.queue_command(cfg.db_dsn, "browse_act", args, device="server")
        device_commands.take_pending(cfg.db_dsn, device_id)
        device_commands.post_result(
            cfg.db_dsn, device_id, cid, status=status, result={"url": landed}
        )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert pages_opened(cfg.db_dsn, now - timedelta(minutes=1), now + timedelta(minutes=1)) == [
        "https://a.io/",
        "https://a.io/2",
        "https://a.io/3",
    ]
    assert pages_opened(cfg.db_dsn, now + timedelta(minutes=1), now + timedelta(minutes=2)) == []


def test_research_slash_command(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    asyncio.run(_research_slash(monkeypatch))


async def _research_slash(monkeypatch: pytest.MonkeyPatch) -> None:
    from pawn_agent.core.coworker import slash
    from pawn_server.core import jobs

    started: dict[str, Any] = {}

    async def fake_create(cfg: Any, **kw: Any) -> Any:
        started.update(kw)
        return SimpleNamespace(id="job-9", payload={"note_path": "Pawn/Reads/2026-12-03 q.md"})

    monkeypatch.setattr(jobs, "create_research_job", fake_create)
    cfg = SimpleNamespace(coworker=SimpleNamespace(enabled=False))
    usage = await slash.resolve_chat_message(cfg, "/research", registry=object())
    assert usage.mode == "reply" and "Usage: /research" in usage.text
    reply = await slash.resolve_chat_message(
        cfg, "/research https://nvd.nist.gov nginx CVEs", registry="REG"
    )
    assert (
        reply.mode == "reply"
        and "job-9" in reply.text
        and "[[Pawn/Reads/2026-12-03 q]]" in reply.text
    )
    assert started == {"registry": "REG", "question": "nginx CVEs", "url": "https://nvd.nist.gov"}
    offline = await slash.resolve_chat_message(cfg, "/research x", registry=None)
    assert "runs in pawn-server" in offline.text


def test_page_links_are_cleaned_and_listed() -> None:
    class Linky(FakeBrowse):
        def call(self, tool: str, args: dict[str, Any], *, timeout: float = 60.0) -> Any:
            out = super().call(tool, args, timeout=timeout)
            if tool == "execute":
                out["links"] = [
                    ["  Story   one ", "https://a.example/1"],
                    ["dup", "https://a.example/1"],
                    ["js", "javascript:void(0)"],
                    ["", "https://a.example/empty"],
                    "junk",
                    ["Story two", "https://b.example/2"],
                ]
            return out

    args = validate_args("browse_read", {"op": "open", "url": "https://example.com/"})
    result = browse_commands.run_browse_read(Linky(), args)
    assert result["links"] == [
        ["Story one", "https://a.example/1"],
        ["Story two", "https://b.example/2"],
    ]
    text = browse_commands.describe_browse(
        {"status": "ok", "tool": "browse_read", "args": args, "result": result}
    )
    assert "- Story one → https://a.example/1" in text and "never invent URLs" in text
