"""Refuse to run a demo command unless everything resolves to the demo.

``pawn_core.config`` and Alembic read ``pawnai.yaml`` from the working folder
and ignore ``PAWN_AGENT_CONFIG``, so a command started in the checkout would
use the live database. Run through ``demo/run.py``; this module is the check.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

RUNTIME = Path(os.environ.get("PAWN_DEMO_HOME") or Path.home() / ".local/share/pawn-demo").resolve()
DSN = "postgresql+psycopg://demo:demo@127.0.0.1:5434/pawndemo"
S3 = "http://127.0.0.1:9100"
ALLOWED_ENV = ("PAWN_DEMO_HOME", "PAWN_MODELS__SPEECH", "PAWN_EXTENSION_DIR")


def problems() -> list[str]:
    """Every setting that does not point at the demo."""
    stray = sorted(
        k
        for k in os.environ
        if (k == "DATABASE_URL" or k.startswith("PAWN_")) and not k.startswith(ALLOWED_ENV)
    )

    from pawn_agent.utils.config import load_config
    from pawn_core.config import PawnConfig

    bad: list[str] = []

    def check(name: str, got: object, want: object) -> None:
        if got != want:
            # Never print the value: outside the demo it can hold live credentials.
            bad.append(f"{name} is not the demo's")

    check("working folder", Path.cwd().resolve(), RUNTIME)
    check("environment", stray, [])
    core, cfg = PawnConfig(), load_config()
    for label, c in (("core", core), ("agent", cfg)):
        check(f"{label} database", c.db_dsn, DSN)
        check(f"{label} s3", (c.s3.bucket, c.s3.endpoint_url) if c.s3 else None, ("demo-audio", S3))
        check(f"{label} vault", (c.vault.s3.bucket, c.vault.s3.endpoint_url), ("demo-vault", S3))
    check("state_dir", Path(cfg.agent.sallm.state_dir), RUNTIME / "state")
    check("api address", (cfg.api.host, cfg.api.port), ("127.0.0.1", 8100))
    check("matrix_bot", cfg.matrix_bot.enabled, False)
    check("queues", (cfg.agent_queue, cfg.diarize_queue, cfg.queue_producers), (None, None, None))
    check("model providers", sorted(cfg.agent.providers), ["ollama"])
    check("backup.pg_dump", cfg.backup.pg_dump, "docker:pawn-demo-postgres")
    check("backup.s3", cfg.backup.s3.bucket, "")
    check("browse relay port", cfg.browse.server.relay_port, 19998)
    return bad


def tool_subprocess_dsn() -> str:
    """The DSN as an agent tool sees it: a child process without flags."""
    code = "from pawn_agent.utils.config import load_config; print('DSN=' + load_config().db_dsn)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return out.stdout.split("DSN=")[-1].strip()


def main() -> int:
    bad = problems()
    if not bad and tool_subprocess_dsn() != DSN:
        bad.append("an agent tool subprocess uses another database")
    for line in bad:
        print(f"demo guard: {line}", file=sys.stderr)
    if bad:
        print("demo guard: REFUSED", file=sys.stderr)
        return 1
    print("demo guard: ok (database :5434, storage :9100, state in the demo folder)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
