"""Browser extension package, installs and version check (extension_dist)."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from pawn_server.core import extension_dist as ed

REAL = Path(__file__).resolve().parents[1] / "browser-extension" / "pawn"


@pytest.fixture
def ext(tmp_path, monkeypatch):
    root = tmp_path / "ext"
    (root / "content").mkdir(parents=True)
    (root / "connectors").mkdir()
    (root / "icons").mkdir()
    (root / "manifest.json").write_text(json.dumps({"version": "1.2.3"}))
    (root / "manifest.firefox.json").write_text(json.dumps({"version": "1.2.3", "ff": 1}))
    (root / "background.js").write_text("// bg")
    (root / "content" / "a.js").write_text("a")
    (root / "connectors" / "device.js").write_text("d")
    (root / "icons" / "i.png").write_bytes(b"\x89PNG")
    (root / "connectors" / ".hidden").write_text("x")
    (root / "README.md").write_text("not shipped")
    monkeypatch.setenv("PAWN_EXTENSION_DIR", str(root))
    state = tmp_path / "state"
    monkeypatch.setattr(
        "pawn_agent.utils.config.state_dir_of", lambda cfg: state, raising=False
    )
    return root


def test_package_and_zip(ext):
    files = [p for p, _ in ed.package_entries()]
    assert files == sorted(
        ["manifest.json", "background.js", "content/a.js", "connectors/device.js", "icons/i.png"]
    )
    data, name = ed.zip_bytes("chrome")
    assert name == "pawn-capture-1.2.3.zip"
    names = zipfile.ZipFile(io.BytesIO(data)).namelist()
    assert "pawn-capture/manifest.json" in names and "pawn-capture/README.md" not in names
    ff, ff_name = ed.zip_bytes("firefox")
    assert ff_name == "pawn-capture-firefox-1.2.3.zip"
    manifest = zipfile.ZipFile(io.BytesIO(ff)).read("pawn-capture/manifest.json")
    assert json.loads(manifest)["ff"] == 1
    with pytest.raises(ed.ExtensionError):
        ed.zip_bytes("safari")


def test_hash_changes_with_content_not_version(ext):
    before = ed.latest()["hash"]
    (ext / "content" / "a.js").write_text("b")
    after = ed.latest()
    assert after["hash"] != before and after["version"] == "1.2.3"


def test_hello_overview_reload_forget(ext):
    cfg = SimpleNamespace()
    ship = ed.latest()
    with pytest.raises(ed.ExtensionError):
        ed.hello(cfg, {"install_id": "bad id!"})
    res = ed.hello(cfg, {"install_id": "abc", "version": "1.2.2", "hash": "old", "lend": True})
    assert res["up_to_date"] is False and res["latest_hash"] == ship["hash"] and not res["reload"]
    assert "content/a.js" in res["files"]
    view = ed.overview(cfg)
    [inst] = view["installs"]
    assert inst["state"] == "outdated" and inst["online"] and inst["lend"]

    ed.request_reload(cfg, "abc")
    assert ed.overview(cfg)["installs"][0]["reload_pending"]
    res = ed.hello(cfg, {"install_id": "abc", "version": "1.2.3", "hash": ship["hash"]})
    assert res["reload"] and res["up_to_date"]
    # Delivered once.
    assert not ed.hello(cfg, {"install_id": "abc", "hash": ship["hash"]})["reload"]
    assert ed.overview(cfg)["installs"][0]["state"] == "current"

    with pytest.raises(ed.ExtensionError):
        ed.request_reload(cfg, "nope")
    ed.forget(cfg, "abc")
    assert ed.overview(cfg)["installs"] == []


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_hash_matches_python():
    """connectors/device.js filesHash and extension_dist.files_hash agree."""
    entries = ed.package_entries("chrome", REAL)
    script = """
const crypto = require('crypto'); const fs = require('fs'); const path = require('path');
const [root, list] = [process.argv[1], JSON.parse(process.argv[2])];
const h = (b) => crypto.createHash('sha256').update(b).digest('hex');
const lines = [...list].sort().map((p) => `${p}\\0${h(fs.readFileSync(path.join(root, p)))}\\n`);
process.stdout.write(h(Buffer.from(lines.join(''), 'utf8')));
"""
    files = [p for p, _ in entries]
    out = subprocess.run(
        ["node", "-e", script, str(REAL), json.dumps(files)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert out == ed.files_hash(entries)
    # The JS side really uses that rule.
    src = (REAL / "connectors" / "device.js").read_text()
    assert "${path}\\0${hex(await crypto.subtle.digest(\"SHA-256\", bytes))}\\n" in src


def test_reload_report_tells_whether_chrome_reloaded(ext):
    cfg = SimpleNamespace()
    at = 1_800_000_000_000
    ed.hello(cfg, {"install_id": "r1", "version": "1.2.3", "last_reload": {"at": at, "from": "1.2.2"}})
    rep = ed.overview(cfg)["installs"][0]["last_reload"]
    assert rep["took"] is True and rep["from"] == "1.2.2"
    ed.hello(cfg, {"install_id": "r1", "version": "1.2.3", "last_reload": {"at": at, "from": "1.2.3", "error": "x"}})
    rep = ed.overview(cfg)["installs"][0]["last_reload"]
    assert rep["took"] is False and rep["error"] == "x"
    ed.hello(cfg, {"install_id": "r1", "version": "1.2.3", "last_reload": "junk"})
    assert ed.overview(cfg)["installs"][0]["last_reload"] is None


def test_reload_report_uses_boot_id(ext):
    cfg = SimpleNamespace()
    attempt = {"at": 1_800_000_000_000, "from": "1.2.3", "boot": "b1"}
    ed.hello(cfg, {"install_id": "r2", "version": "1.2.3", "boot_id": "b1", "last_reload": attempt})
    assert ed.overview(cfg)["installs"][0]["last_reload"]["took"] is False
    ed.hello(cfg, {"install_id": "r2", "version": "1.2.3", "boot_id": "b2", "last_reload": attempt})
    assert ed.overview(cfg)["installs"][0]["last_reload"]["took"] is True


def test_hello_keeps_activity_log_tail(ext):
    cfg = SimpleNamespace()
    at = 1_800_000_000_000
    lines = [{"at": at + n, "level": "info", "msg": f"line {n}", "cmd": "c1"} for n in range(100)]
    lines += [{"at": "bad", "msg": "dropped"}, "junk", {"at": at, "level": "loud", "msg": "x" * 900}]
    ed.hello(cfg, {"install_id": "l1", "version": "1.2.3", "log": lines})
    log = ed.overview(cfg)["installs"][0]["log"]
    assert len(log) == 78  # last 80 sent, two invalid
    assert log[-1]["level"] == "info" and len(log[-1]["msg"]) == 500
    assert log[0]["msg"] == "line 23" and log[0]["cmd"] == "c1" and log[0]["at"].startswith("2027-")
    # An older build sends no log: the last one stays.
    ed.hello(cfg, {"install_id": "l1", "version": "1.2.3"})
    assert len(ed.overview(cfg)["installs"][0]["log"]) == 78
