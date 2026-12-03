"""Recipes and pulses for the agent (docs/BROWSE.md).

Registered as four CliTools whose argv fixes the first positional COMMAND:

- ``recipe_propose`` (propose): save a recipe note and dry-run it.
- ``recipe_run`` (run): run a saved recipe now (dry run) and print its JSON.
- ``pulse_propose`` (pulse): propose running a recipe on a schedule; the user
  approves it (inbox, or ``pawn-server pulses approve``). Nothing runs before.
- ``pulses_list`` (list): the pulses and how they are doing.
"""

from __future__ import annotations

import argparse
from typing import Any
from urllib.parse import urlparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _dry_run(cfg: Any, recipe: Any, device: str) -> dict[str, Any]:
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.routing import resolve_browser  # noqa: PLC0415

    return device_commands.run_command(
        cfg.db_dsn,
        "browse_run",
        {
            "recipe": recipe.slug,
            "sha256": recipe.sha256,
            "dry_run": True,
            "timeout_s": int(cfg.browse.command_timeout_s) - 5,
        },
        device=resolve_browser(cfg, device, "browse_run"),
        timeout_s=float(cfg.browse.command_timeout_s) + 10,
        fresh_s=float(cfg.devices.presence_fresh_s),
    )


def _propose(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser import recipes  # noqa: PLC0415

    if not ns.name or not ns.start_url:
        return fail("recipe_propose needs --name and --start-url")
    script = read_content_file(ns.script_file) if ns.script_file else (ns.script or "")
    start_url = ns.start_url if "://" in ns.start_url else "https://" + ns.start_url
    host = urlparse(start_url).hostname or ""
    if not host or not start_url.startswith(("http://", "https://")):
        return fail("--start-url must be an http(s) URL")
    origins = [host] + [
        h.strip() for h in (ns.allow or "").split(",") if h.strip() and h.strip() != host
    ]
    recipe = recipes.Recipe(
        slug=recipes.slugify(ns.slug or ns.name),
        name=ns.name.strip(),
        start_url=start_url,
        script=script.strip(),
        origins=origins,
        read_only=not ns.interactive,
        runs_on=ns.device or "",
        id_field=ns.id_field,
        steps=ns.steps or "",
    )
    try:
        recipes.check_script(recipe.script)
    except recipes.RecipeError as exc:
        return fail(str(exc))
    store = vault_store_from_config(cfg)
    key = recipes.save_recipe(cfg, store, recipe)
    view = _dry_run(cfg, recipe, ns.device or "")
    out = [f"Saved recipe {recipe.slug} at {key} (hash {recipe.sha256[:12]})."]
    if view["status"] != "ok":
        out.append(device_commands.describe(view))
        out.append("Fix the script and call recipe_propose again with the same --name.")
        print_out("\n".join(out))
        return 1
    output = (view.get("result") or {}).get("output")
    problem = recipes.shape_error(output, recipe.id_field)
    out.append(device_commands.describe({**view, "args": {"max_chars": 3000}}))
    if problem:
        out.append(f"Problem: {problem}. Fix the script and propose again.")
        print_out("\n".join(out))
        return 1
    recipe.schema = recipes.infer_schema(output)
    if recipe.schema:
        # Not part of the hash: saving it keeps the dry run's approval-free hash.
        recipes.save_recipe(cfg, store, recipe)
        out.append(f"Output schema saved: {_schema_line(recipe.schema)}.")
    out.append(
        f"Dry run OK. To watch it, call pulse_propose --recipe {recipe.slug} with "
        "--every or --cron and a condition; the user approves it before it runs."
    )
    print_out("\n".join(out))
    return 0


def _run(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser import recipes  # noqa: PLC0415

    if not ns.recipe:
        return fail("recipe_run needs --recipe SLUG")
    try:
        recipe = recipes.load_recipe(cfg, vault_store_from_config(cfg), ns.recipe)
    except recipes.RecipeError as exc:
        return fail(str(exc))
    view = _dry_run(cfg, recipe, ns.device or recipe.runs_on or "")
    out = device_commands.describe({**view, "args": {"max_chars": ns.max_chars or 6000}})
    if view["status"] != "ok":
        print_out(out)
        return 1
    output = (view.get("result") or {}).get("output")
    problem = recipes.shape_error(output, recipe.id_field, recipe.schema)
    if problem:
        print_out(f"{out}\nProblem: {problem}.")
        return 1
    print_out(out)
    return 0


def _schema_line(schema: dict[str, Any]) -> str:
    """``id: string, price: number|null, …`` for the agent's receipt."""
    obj = schema.get("items") if schema.get("type") == "array" else schema
    props = (obj or {}).get("properties") or {}
    required = set((obj or {}).get("required") or [])
    parts = []
    for key, spec in props.items():
        kind = spec.get("type")
        kind = "|".join(kind) if isinstance(kind, list) else str(kind)
        parts.append(f"{key}: {kind}" + ("" if key in required else "?"))
    return ", ".join(parts[:20]) + (" …" if len(parts) > 20 else "")


def _pulse(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import pulses  # noqa: PLC0415
    from pawn_server.core.browser import recipes  # noqa: PLC0415

    if not ns.recipe:
        return fail("pulse_propose needs --recipe SLUG")
    try:
        recipe = recipes.load_recipe(cfg, vault_store_from_config(cfg), ns.recipe)
        recipes.check_script(recipe.script)
    except recipes.RecipeError as exc:
        return fail(str(exc))
    condition = ns.expr if ns.when == "code" else ns.criteria if ns.when == "llm" else None
    settings = cfg.browse.pulses
    try:
        view = pulses.create_pulse(
            cfg.db_dsn,
            name=ns.name or recipe.name,
            recipe=recipe.slug,
            sha256=recipe.sha256,
            device=ns.device or recipe.runs_on or "",
            every=ns.every,
            cron=ns.cron,
            timezone_name=settings.timezone or cfg.agent_scheduler.default_timezone,
            condition_kind=ns.when,
            condition=condition,
            interrupt=ns.interrupt,
            min_interval_s=int(settings.min_interval_s),
        )
    except pulses.PulseError as exc:
        return fail(str(exc))
    cond = ns.when + (f" ({condition})" if condition else "")
    item = pulses.proposal_item(
        cfg,
        view,
        f"Start pulse {view['name']}? {view['schedule']}, alert on {cond}"
        + (", interrupting you" if ns.interrupt else ""),
        f"Runs recipe {recipe.slug} on {recipe.start_url} (origins: {', '.join(recipe.origins)}; "
        f"{'read-only' if recipe.read_only else 'can click and type'}).",
    )
    where = f"approve {item['short_id']} in the inbox, or " if item else ""
    print_out(
        f"Proposed pulse {view['id']} ({view['name']}): {view['schedule']}, alert on {cond}. "
        f"It does not run until the user approves it: {where}"
        f"`pawn-server pulses approve {view['id']}`. The first run records a baseline; "
        "alerts start from the second."
    )
    return 0


def _list(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import pulses  # noqa: PLC0415

    rows = pulses.list_pulses(cfg.db_dsn)
    if not rows:
        print_out("No pulses yet.")
        return 0
    lines = []
    for p in rows:
        bits = [f"{p['id']} {p['name']}: {p['status']}", p["schedule"], f"on {p['condition_kind']}"]
        if p["last_run_at"]:
            bits.append(f"last run {p['last_run_at'][:16]}")
        if p["last_alert_at"]:
            bits.append(f"last alert {p['last_alert_at'][:16]}")
        if p["paused_reason"]:
            bits.append(f"paused: {p['paused_reason']}")
        if p["last_error"]:
            bits.append(f"last error: {str(p['last_error'])[:120]}")
        lines.append(" · ".join(bits))
    print_out("\n".join(lines))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recipes", description="Recipes and pulses.")
    parser.add_argument("command", choices=["propose", "run", "pulse", "list"])
    parser.add_argument("--name", default=None)
    parser.add_argument("--slug", default=None, help="propose: note name (default from --name)")
    parser.add_argument("--start-url", default=None)
    parser.add_argument("--allow", default=None, help="Extra hosts the tab may load")
    parser.add_argument("--steps", default=None, help="What the recipe does, in plain words")
    parser.add_argument("--script", default=None, help="Short script inline")
    parser.add_argument("--script-file", default=None, help="Script file (@note)")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--interactive", action="store_true", help="The script clicks/types")
    parser.add_argument("--recipe", default=None, help="Recipe slug")
    parser.add_argument("--every", default=None, help="pulse: 30m, 2h, 1d")
    parser.add_argument("--cron", default=None, help="pulse: cron expression")
    parser.add_argument("--when", default="new", choices=["new", "changed", "code", "llm"])
    parser.add_argument("--expr", default=None, help="pulse --when code: e.g. num(price) < 200")
    parser.add_argument("--criteria", default=None, help="pulse --when llm: what matters")
    parser.add_argument("--interrupt", action="store_true", help="pulse: notify, not just inbox")
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--config", default=None)
    ns = parser.parse_args(argv)
    try:
        cfg = load_agent_config(ns.config)
        handler = {"propose": _propose, "run": _run, "pulse": _pulse, "list": _list}[ns.command]
        return handler(cfg, ns)
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc) or type(exc).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
