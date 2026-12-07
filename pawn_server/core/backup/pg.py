"""PostgreSQL dump and restore for backups (docs/BACKUP.md#database).

Preferred: ``pg_dump -Fc`` (custom format, compressed) from PATH or inside
the Postgres container (``docker exec``). When neither is reachable, or the
client is too old for the server, the fallback is a pure-Python export: one
``COPY … TO STDOUT (FORMAT csv, HEADER)`` per table in a single
``REPEATABLE READ`` transaction, plus the alembic revision and sequence
values. Restoring that form runs ``alembic upgrade <revision>`` first, then
``COPY … FROM STDIN`` with foreign-key triggers off.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_CONTAINER = "pawn-diarize-postgres"
REPO_ROOT = Path(__file__).resolve().parents[3]
DUMP_MEMBER = "db/pawn.dump"
COPY_DIR = "db/copy"


class PgError(Exception):
    """A dump or restore step failed."""


@dataclass
class DbTarget:
    host: str
    port: int
    user: str
    password: str
    database: str
    libpq_dsn: str  # for psycopg


def db_target(dsn: str) -> DbTarget:
    from sqlalchemy.engine import make_url  # noqa: PLC0415

    url = make_url(dsn)
    plain = url.set(drivername="postgresql")
    return DbTarget(
        host=url.host or "localhost",
        port=int(url.port or 5432),
        user=url.username or "postgres",
        password=url.password or "",
        database=url.database or "postgres",
        libpq_dsn=plain.render_as_string(hide_password=False),
    )


@dataclass
class PgPlan:
    """How to reach pg_dump / pg_restore: ``binary``, ``docker`` or ``copy``."""

    kind: str
    binary_dir: Optional[str] = None  # binary: directory holding pg_dump/pg_restore
    container: Optional[str] = None
    candidates: list["PgPlan"] = field(default_factory=list)

    def label(self) -> str:
        if self.kind == "binary":
            return f"pg_dump ({self.binary_dir})"
        if self.kind == "docker":
            return f"docker exec {self.container} pg_dump"
        return "python COPY"


def _docker_running(container: str) -> bool:
    if not shutil.which("docker"):
        return False
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv
            ["docker", "inspect", "-f", "{{.State.Running}}", container],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "true"


def resolve_plans(setting: str) -> list[PgPlan]:
    """Ordered plans to try for ``backup.pg_dump`` (*auto* tries all)."""
    setting = (setting or "auto").strip()
    if setting == "copy":
        return [PgPlan("copy")]
    if setting.startswith("docker:"):
        return [PgPlan("docker", container=setting.split(":", 1)[1] or DEFAULT_CONTAINER)]
    if setting != "auto":
        path = Path(setting).expanduser()
        directory = path.parent if path.name.startswith("pg_dump") else path
        return [PgPlan("binary", binary_dir=str(directory))]
    plans: list[PgPlan] = []
    found = shutil.which("pg_dump")
    if found:
        plans.append(PgPlan("binary", binary_dir=str(Path(found).parent)))
    if _docker_running(DEFAULT_CONTAINER):
        plans.append(PgPlan("docker", container=DEFAULT_CONTAINER))
    plans.append(PgPlan("copy"))
    return plans


def _tool_argv(
    plan: PgPlan, tool: str, target: DbTarget, args: list[str]
) -> tuple[list[str], dict]:
    env = dict(os.environ)
    env["PGPASSWORD"] = target.password
    if plan.kind == "binary":
        exe = str(Path(plan.binary_dir or "") / tool)
        argv = [exe, "-h", target.host, "-p", str(target.port), "-U", target.user]
        return argv + args + ["-d", target.database], env
    # Inside the container: local socket, the same role and database. The
    # password travels as an inherited env var name, never on the command line.
    argv = ["docker", "exec", "-i", "-e", "PGPASSWORD", plan.container or DEFAULT_CONTAINER, tool]
    return argv + ["-U", target.user] + args + ["-d", target.database], env


# ── dump ──────────────────────────────────────────────────────────────────────


def _dump_with_tool(plan: PgPlan, target: DbTarget, writer: Any) -> dict[str, Any]:
    argv, env = _tool_argv(plan, "pg_dump", target, ["-Fc", "--no-owner", "--no-acl"])
    with tempfile.TemporaryFile(dir=str(writer.final_path.parent)) as out:
        proc = subprocess.run(  # noqa: S603 - argv built from config, no shell
            argv, stdout=out, stderr=subprocess.PIPE, env=env, timeout=6 * 3600
        )
        if proc.returncode != 0:
            raise PgError(
                f"{plan.label()} exited {proc.returncode}: "
                f"{proc.stderr.decode('utf-8', 'replace').strip()[-800:]}"
            )
        out.seek(0)
        if out.read(5) != b"PGDMP":
            raise PgError(f"{plan.label()} did not produce a custom-format dump")
        out.seek(0)
        size = writer.add_stream(DUMP_MEMBER, out)
    return {"method": plan.kind, "tool": plan.label(), "bytes": size}


def _connect(target: DbTarget) -> Any:
    import psycopg  # noqa: PLC0415

    return psycopg.connect(target.libpq_dsn)


def _dump_with_copy(target: DbTarget, writer: Any) -> dict[str, Any]:
    from psycopg import sql  # noqa: PLC0415

    tables: dict[str, int] = {}
    total = 0
    with _connect(target) as conn:
        from psycopg import IsolationLevel  # noqa: PLC0415

        conn.isolation_level = IsolationLevel.REPEATABLE_READ
        conn.read_only = True
        names = [
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
            ).fetchall()
        ]
        revision = None
        if "alembic_version" in names:
            row = conn.execute("SELECT version_num FROM alembic_version").fetchone()
            revision = row[0] if row else None
        sequences = {
            r[0]: r[1]
            for r in conn.execute(
                "SELECT sequencename, last_value FROM pg_sequences WHERE schemaname = 'public'"
            ).fetchall()
        }
        extensions = [r[0] for r in conn.execute("SELECT extname FROM pg_extension").fetchall()]
        with conn.cursor() as cur:
            for name in names:
                stmt = sql.SQL("COPY {} TO STDOUT (FORMAT csv, HEADER)").format(
                    sql.Identifier("public", name)
                )
                rows = 0
                with tempfile.TemporaryFile(dir=str(writer.final_path.parent)) as staged:
                    with gzip.GzipFile(fileobj=staged, mode="wb", mtime=0) as gz:
                        with cur.copy(stmt) as copy:
                            for chunk in copy:
                                data = bytes(chunk)
                                rows += data.count(b"\n")
                                gz.write(data)
                    staged.seek(0)
                    total += writer.add_stream(f"{COPY_DIR}/{name}.csv.gz", staged)
                tables[name] = max(
                    rows - 1, 0
                )  # header line; rows are approximate for multiline text
        conn.rollback()
    meta = {
        "revision": revision,
        "tables": sorted(tables),
        "sequences": sequences,
        "extensions": extensions,
    }
    total += writer.add_bytes(f"{COPY_DIR}/meta.json", json.dumps(meta, indent=2).encode())
    return {
        "method": "copy",
        "tool": "python COPY",
        "bytes": total,
        "tables": len(tables),
        "revision": revision,
    }


def dump_database(dsn: str, setting: str, writer: Any) -> tuple[dict[str, Any], list[str]]:
    """Dump the database into *writer*; returns (section, warnings)."""
    target = db_target(dsn)
    warnings: list[str] = []
    plans = resolve_plans(setting)
    last: Optional[Exception] = None
    for plan in plans:
        try:
            if plan.kind == "copy":
                return _dump_with_copy(target, writer), warnings
            return _dump_with_tool(plan, target, writer), warnings
        except Exception as exc:  # noqa: BLE001 - try the next plan
            last = exc
            if len(plans) > 1 and plan is not plans[-1]:
                warnings.append(f"{plan.label()} failed, trying the next method: {exc}")
                logger.warning("backup: %s failed: %s", plan.label(), exc)
    raise PgError(str(last) if last else "no dump method available")


# ── restore ───────────────────────────────────────────────────────────────────


def non_empty_tables(dsn: str) -> list[str]:
    """Public tables (except ``alembic_version``) that hold at least one row."""
    from psycopg import sql  # noqa: PLC0415

    target = db_target(dsn)
    out: list[str] = []
    with _connect(target) as conn:
        names = [
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename"
            ).fetchall()
        ]
        for name in names:
            if name == "alembic_version":
                continue
            q = sql.SQL("SELECT EXISTS (SELECT 1 FROM {})").format(sql.Identifier("public", name))
            if conn.execute(q).fetchone()[0]:
                out.append(name)
    return out


def restore_dump(dsn: str, setting: str, reader: IO[bytes]) -> str:
    """``pg_restore --clean --if-exists`` the custom-format dump on stdin."""
    target = db_target(dsn)
    plans = [p for p in resolve_plans(setting) if p.kind != "copy"]
    if not plans:
        raise PgError(
            "this archive holds a pg_dump file; restoring it needs pg_restore on PATH "
            "or a running Postgres container (backup.pg_dump: docker:<name>)"
        )
    plan = plans[0]
    argv, env = _tool_argv(
        plan,
        "pg_restore",
        target,
        ["--clean", "--if-exists", "--no-owner", "--no-acl", "--exit-on-error"],
    )
    proc = subprocess.Popen(  # noqa: S603 - argv built from config, no shell
        argv, stdin=subprocess.PIPE, stderr=subprocess.PIPE, env=env
    )
    assert proc.stdin is not None
    try:
        shutil.copyfileobj(reader, proc.stdin, 1024 * 1024)
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise PgError(f"pg_restore exited {proc.returncode}: {stderr.strip()[-800:]}")
    return plan.label()


def alembic_upgrade(revision: str) -> None:
    proc = subprocess.run(  # noqa: S603 - fixed argv
        [sys.executable, "-m", "alembic", "upgrade", revision],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise PgError(f"alembic upgrade {revision} failed: {proc.stderr.strip()[-800:]}")


def restore_copy(
    dsn: str, tables: dict[str, IO[bytes]], meta: dict[str, Any], *, truncate: bool
) -> int:
    """Load ``COPY`` CSVs (gzip readers keyed by table) into an upgraded schema."""
    from psycopg import sql  # noqa: PLC0415

    target = db_target(dsn)
    loaded = 0
    with _connect(target) as conn:
        conn.execute("SET session_replication_role = replica")
        existing = {
            r[0]
            for r in conn.execute(
                "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"
            ).fetchall()
        }
        for name, reader in tables.items():
            if name == "alembic_version" or name not in existing:
                continue
            ident = sql.Identifier("public", name)
            if truncate:
                conn.execute(sql.SQL("TRUNCATE {} CASCADE").format(ident))
            stmt = sql.SQL("COPY {} FROM STDIN (FORMAT csv, HEADER)").format(ident)
            with conn.cursor() as cur, cur.copy(stmt) as copy:
                with gzip.GzipFile(fileobj=reader, mode="rb") as gz:
                    while True:
                        chunk = gz.read(1024 * 1024)
                        if not chunk:
                            break
                        copy.write(chunk)
            loaded += 1
        for seq, value in (meta.get("sequences") or {}).items():
            if value is None:
                continue
            conn.execute(
                sql.SQL("SELECT setval({}, %s, true)").format(sql.Literal(f"public.{seq}")),
                (value,),
            )
        conn.execute("SET session_replication_role = origin")
        conn.commit()
    return loaded
