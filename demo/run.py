"""Run a command inside the demo: rendered config, clean environment, guard first.

.venv/bin/python demo/run.py pawn-server serve --no-queue
.venv/bin/python demo/run.py python demo/seed.py
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNTIME = Path(os.environ.get("PAWN_DEMO_HOME") or Path.home() / ".local/share/pawn-demo").resolve()
BIN = REPO / ".venv/bin"


def render() -> None:
    """Write the demo's pawnai.yaml and alembic.ini into the runtime folder."""
    for sub in ("state", "audio"):
        (RUNTIME / sub).mkdir(parents=True, exist_ok=True)
    text = (REPO / "demo/pawnai.demo.yaml").read_text()
    text = text.replace("@REPO@", str(REPO)).replace("@RUNTIME@", str(RUNTIME))
    (RUNTIME / "pawnai.yaml").write_text(text)
    ini = (REPO / "alembic.ini").read_text()
    ini = ini.replace("script_location = migrations", f"script_location = {REPO}/migrations")
    (RUNTIME / "alembic.ini").write_text(ini)


def clean_env() -> dict[str, str]:
    """The caller's environment without anything that could redirect Pawn."""
    drop = ("PAWN_", "HF_", "OPENAI_", "ANTHROPIC_", "DATABASE_URL")
    env = {k: v for k, v in os.environ.items() if not k.startswith(drop)}
    env["PAWN_DEMO_HOME"] = str(RUNTIME)
    env["PATH"] = f"{BIN}:{env.get('PATH', '')}"
    env["PYTHONPATH"] = f"{REPO}:{REPO}/demo/site"
    return env


def main(argv: list[str]) -> int:
    if RUNTIME == REPO or REPO in RUNTIME.parents:
        print("PAWN_DEMO_HOME must be outside the checkout", file=sys.stderr)
        return 1
    render()
    env = clean_env()
    guard = subprocess.run([str(BIN / "python"), str(REPO / "demo/guard.py")], cwd=RUNTIME, env=env)
    if guard.returncode or not argv:
        return guard.returncode
    argv = [str(REPO / a) if a.startswith("demo/") else a for a in argv]
    os.chdir(RUNTIME)
    os.execvpe(argv[0], argv, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
