"""Recipes and pulses for the agent (docs/BROWSE.md).

Registered as CliTools whose argv fixes the first positional COMMAND (and,
for the pulse tools, ``--conversation KEY``: the chat the agent runs in):

- ``recipe_propose`` (propose): save a recipe note and dry-run it.
- ``recipe_run`` (run): run a saved recipe now (dry run) and print its JSON.
- ``pulse_propose`` (pulse): propose running a recipe on a schedule; the user
  approves it (inbox, or ``pawn-server pulses approve``). Nothing runs before.
- ``pulses_list`` (list): the pulses and how they are doing, this chat's first.
- ``pulse_show`` (show): one pulse, its recent runs and events, sample entries.
- ``pulse_feed`` (feed): what a pulse has seen — entries with titles, links,
  fields, trends; filter by unread / alerted / new / saved / since.
- ``pulse_mark`` (mark): mark entries read / unread / saved.
- ``pulse_subscribe`` (subscribe): send a pulse's alerts (or a daily digest)
  to this chat or a board, optionally with a reaction turn.
- ``pulse_update`` (update): pause / resume / run now / schedule / condition /
  interrupt / name / device, or delete with ``--confirm``. Changes are applied
  at once and logged as events the user can undo; approval stays the user's.
"""

from __future__ import annotations

import argparse
from typing import Any
from urllib.parse import urlparse

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out

#: A list dry run below this gets a hint about feeds that load on scroll.
_FEW_ENTRIES = 8


def _dry_run(cfg: Any, recipe: Any, device: str) -> dict[str, Any]:
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser.routing import (  # noqa: PLC0415
        command_timeout_s,
        resolve_browser,
    )

    target = resolve_browser(cfg, device, "browse_run", recipe.start_url)
    budget = command_timeout_s(cfg, target)
    return device_commands.run_command(
        cfg.db_dsn,
        "browse_run",
        {
            "recipe": recipe.slug,
            "sha256": recipe.sha256,
            "dry_run": True,
            "timeout_s": int(budget) - 5,
        },
        device=target,
        timeout_s=budget + 10,
        fresh_s=float(cfg.devices.presence_fresh_s),
    )


def _propose(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415
    from pawn_core.onion import with_scheme  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core import device_commands  # noqa: PLC0415
    from pawn_server.core.browser import recipes  # noqa: PLC0415

    if not ns.name or not ns.start_url:
        return fail("recipe_propose needs --name and --start-url")
    script = read_content_file(ns.script_file) if ns.script_file else (ns.script or "")
    start_url = with_scheme(ns.start_url)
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
    if isinstance(output, list) and len(output) < _FEW_ENTRIES:
        out.append(
            f"Only {len(output)} entries. If the page is a feed that loads more on scroll, "
            "make the script scroll (window.scrollTo + page.waitForTimeout in a loop, "
            "collecting entries by id) and propose again; otherwise the pulse misses most of it."
        )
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
    when = ns.when or "new"
    condition = ns.expr if when == "code" else ns.criteria if when == "llm" else None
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
            condition_kind=when,
            condition=condition,
            interrupt=bool(ns.interrupt),
            min_interval_s=int(settings.min_interval_s),
            origin_conversation=ns.conversation,
        )
    except pulses.PulseError as exc:
        return fail(str(exc))
    cond = when + (f" ({condition})" if condition else "")
    item = pulses.proposal_item(
        cfg,
        view,
        f"Start pulse {view['name']}? {view['schedule']}, alert on {cond}"
        + (", interrupting you" if ns.interrupt else ""),
        f"Runs recipe {recipe.slug} on {recipe.start_url} (origins: {', '.join(recipe.origins)}; "
        f"{'read-only' if recipe.read_only else 'can click and type'}).",
    )
    where = f"approve {item['short_id']} in the inbox, or " if item else ""
    verb = "Updated the waiting proposal (no new pulse) for" if view.get("replaced") else "Proposed"
    print_out(
        f"{verb} pulse {view['id']} ({view['name']}): {view['schedule']}, alert on {cond}. "
        f"It does not run until the user approves it: {where}"
        f"`pawn-server pulses approve {view['id']}`. The first run records a baseline; "
        "alerts start from the second."
    )
    return 0


def _pulse_line(p: dict[str, Any]) -> str:
    bits = [f"{p['id']} {p['name']}: {p['status']}", p["schedule"], f"on {p['condition_kind']}"]
    if p["condition"]:
        bits[-1] += f" ({p['condition']})"
    if p["interrupt"]:
        bits.append("interrupts")
    if p["last_run_at"]:
        bits.append(f"last run {p['last_run_at'][:16]}")
    if p["last_alert_at"]:
        bits.append(f"last alert {p['last_alert_at'][:16]}")
    if p["pending_sha256"]:
        bits.append("changed recipe waits for the user's approval")
    if p["paused_reason"]:
        bits.append(f"paused: {p['paused_reason']}")
    if p["last_error"]:
        bits.append(f"last error: {str(p['last_error'])[:120]}")
    return " · ".join(bits)


def _list(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import pulses  # noqa: PLC0415

    rows = pulses.list_pulses(cfg.db_dsn)
    if not rows:
        print_out("No pulses yet.")
        return 0
    here = [p for p in rows if ns.conversation and p["origin_conversation"] == ns.conversation]
    if here and not ns.all:
        others = len(rows) - len(here)
        lines = ["Pulses from this conversation:"] + [_pulse_line(p) for p in here]
        if others:
            lines.append(f"({others} more elsewhere; pulses_list --all lists them.)")
        print_out("\n".join(lines))
        return 0
    print_out("\n".join(_pulse_line(p) for p in rows))
    return 0


def _show(cfg: Any, ns: argparse.Namespace) -> int:
    import json  # noqa: PLC0415

    from pawn_server.core import pulses  # noqa: PLC0415

    if not ns.pulse:
        return fail("pulse_show needs --pulse ID")
    try:
        d = pulses.pulse_detail(cfg, ns.pulse)
    except pulses.PulseError as exc:
        return fail(str(exc))
    r = d["recipe_info"]
    lines = [
        _pulse_line(d),
        f"device: {d['device'] or 'default'}; next run {d['next_run_at'] or '-'}",
    ]
    if r.get("error"):
        lines.append(f"recipe {r['slug']}: {r['error']}")
    else:
        lines.append(
            f"recipe {r['slug']} on {r['start_url']} (origins {', '.join(r['origins'])}; "
            f"{'read-only' if r['read_only'] else 'can click and type'}; "
            f"{'approved' if r['approved'] else 'NOT the approved version'}); "
            f"fields: {', '.join(r['fields']) or 'unknown'}"
        )
        if r.get("steps"):
            lines.append(f"steps: {r['steps'][:400]}")
    lines.append("")
    lines.append("Recent events (newest first):")
    for ev in d["events"][:15]:
        lines.append(f"- {ev['created_at'][:16]} {ev['kind']} ({ev['actor']}): {ev['text'][:200]}")
    from pawn_server.core import pulse_feed, pulse_subs  # noqa: PLC0415

    subs = pulse_subs.list_subscriptions(cfg.db_dsn, pulse_id=d["id"])
    if subs:
        lines.append("")
        lines.append("Subscribers: " + "; ".join(pulse_subs.describe(s) for s in subs))
    feed = pulse_feed.list_entries(cfg.db_dsn, d["id"], status="current", limit=15)
    if feed["totals"]["all"]:
        t = feed["totals"]
        lines.append("")
        lines.append(
            f"Feed: {t['current']} entries ({t['unread']} unread, {t['new']} new in the last "
            f"run, {t['alerted']} alerted, {t['saved']} saved). Newest:"
        )
        lines += [
            f"- {pulse_feed.entry_line(e['data'], feed['display'])}" for e in feed["entries"][:10]
        ]
        lines.append(f"(pulse_feed --pulse {d['id']} for all of it)")
    elif d["sample"]:
        lines.append("")
        lines.append(f"Last seen entries ({len(d['sample'])} shown):")
        lines.append(json.dumps(d["sample"][:15], ensure_ascii=False, default=str)[:4000])
    print_out("\n".join(lines))
    return 0


def _feed(cfg: Any, ns: argparse.Namespace) -> int:
    import json  # noqa: PLC0415

    from pawn_server.core import pulse_feed, pulses  # noqa: PLC0415

    if not ns.pulse:
        return fail("pulse_feed needs --pulse ID")
    try:
        view = pulses.get_pulse(cfg.db_dsn, ns.pulse)
        since = pulse_feed.parse_since(ns.since)
        found = pulse_feed.feed_text(
            cfg.db_dsn,
            view["id"],
            status=ns.status or "current",
            since=since,
            q=ns.q,
            limit=max(1, min(int(ns.limit or 30), 200)),
        )
    except (pulses.PulseError, pulse_feed.DisplayError) as exc:
        return fail(str(exc))
    t = found["totals"]
    head = (
        f"Pulse {view['id']} ({view['name']}): {found['total']} matching "
        f"({t['current']} current, {t['unread']} unread, {t['alerted']} alerted, "
        f"{t['saved']} saved, {t['gone']} gone)."
    )
    if not found["entries"]:
        print_out(head + " Nothing to show.")
        return 0
    if ns.json:
        print_out(head + "\n" + json.dumps(found["entries"], ensure_ascii=False, default=str))
        return 0
    lines = [head]
    for e in found["entries"]:
        flags = [
            f
            for f, on in (
                ("ALERT", e["alerted"]),
                ("unread", not e["read"]),
                ("saved", e["saved"]),
                ("gone", e["gone"]),
            )
            if on
        ]
        line = f"- [{e['key']}] {e['title']}"
        if e["url"] and e["url"] != e["key"]:
            line += f" — {e['url']}"
        elif e["url"]:
            line += " (key is the URL)"
        extras = {
            k: v
            for k, v in e["data"].items()
            if k not in ("title", "url", "id", "name") and not isinstance(v, (dict, list))
        }
        if extras:
            line += " · " + ", ".join(f"{k} {v}" for k, v in list(extras.items())[:6])
        if e.get("trend"):
            line += " · trend " + ", ".join(f"{k} {v}" for k, v in e["trend"].items())
        line += f" · seen {str(e['first_seen'] or '')[:16]}"
        if flags:
            line += " · " + " ".join(flags)
        lines.append(line)
    lines.append(
        f"Mark what you covered: pulse_mark --pulse {view['id']} --keys 'K1|K2' --read "
        "(or --all --read)."
    )
    print_out("\n".join(lines))
    return 0


def _mark(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import pulse_feed, pulses  # noqa: PLC0415

    if not ns.pulse:
        return fail("pulse_mark needs --pulse ID")
    action = ns.as_ or ("read" if ns.read else "save" if ns.save else "unread" if ns.unread else "")
    if not action:
        return fail("say --read, --unread or --save")
    keys = None if ns.all else [k.strip() for k in (ns.keys or "").split("|") if k.strip()]
    if keys is not None and not keys:
        return fail("give --keys K1|K2 (the [key] of each entry) or --all")
    try:
        view = pulses.get_pulse(cfg.db_dsn, ns.pulse)
        changed = pulse_feed.mark(cfg.db_dsn, view["id"], keys, action)
    except (pulses.PulseError, pulse_feed.DisplayError) as exc:
        return fail(str(exc))
    left = pulse_feed.unread_counts(cfg.db_dsn, [view["id"]]).get(view["id"], 0)
    print_out(f"Marked {changed} {action}; {left} unread left in {view['name']}.")
    return 0


def _subscribe(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import pulse_subs, pulses  # noqa: PLC0415

    if not ns.pulse:
        return fail("pulse_subscribe needs --pulse ID")
    try:
        view = pulses.get_pulse(cfg.db_dsn, ns.pulse)
        if ns.unsubscribe:
            subs = pulse_subs.list_subscriptions(cfg.db_dsn, pulse_id=view["id"])
            ref = ns.board or ns.conversation or ""
            gone = [s for s in subs if s["target_ref"] == ref]
            for s in gone:
                pulse_subs.unsubscribe(cfg.db_dsn, s["id"])
            print_out(f"Removed {len(gone)} subscription(s) of {view['name']}.")
            return 0
        kind, ref = ("board", ns.board) if ns.board else ("chat", ns.conversation or "")
        if not ref:
            return fail("give --board NAME, or run it in a chat")
        tz = getattr(cfg.agent_scheduler, "default_timezone", "UTC") or "UTC"
        sub = pulse_subs.subscribe(
            cfg.db_dsn,
            view["id"],
            kind,
            ref,
            mode="digest" if ns.digest or ns.cron else "alert",
            cron=ns.cron,
            react=bool(ns.react),
            timezone_name=tz,
        )
    except (pulses.PulseError, pulse_subs.SubscriptionError) as exc:
        return fail(str(exc))
    print_out(f"Subscribed: {view['name']} → {pulse_subs.describe(sub)}.")
    return 0


def _update(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core import pulses  # noqa: PLC0415

    if not ns.pulse:
        return fail("pulse_update needs --pulse ID")
    actor = "agent"
    try:
        current = pulses.get_pulse(cfg.db_dsn, ns.pulse)
        if ns.delete:
            if ns.confirm != current["id"]:
                return fail(
                    f"delete needs --confirm {current['id']}, after the user said yes in chat"
                )
            pulses.delete_pulse(cfg.db_dsn, current["id"], actor=actor)
            print_out(f"Deleted pulse {current['id']} ({current['name']}); its recipe note stays.")
            return 0
        if ns.pause and ns.resume:
            return fail("give --pause or --resume, not both")
        receipts: list[str] = []
        condition: Any = None
        if ns.when in ("code", "llm"):
            condition = ns.expr if ns.when == "code" else ns.criteria
        elif ns.expr is not None or ns.criteria is not None:
            condition = ns.expr if ns.expr is not None else ns.criteria
        view, event = pulses.update_pulse(
            cfg.db_dsn,
            current["id"],
            every=ns.every,
            cron=ns.cron,
            condition_kind=ns.when,
            condition=condition,
            interrupt=ns.interrupt,
            name=ns.name,
            device=ns.device,
            display=ns.display,
            min_interval_s=int(cfg.browse.pulses.min_interval_s),
            actor=actor,
        )
        if event:
            receipts.append(f"changed: {event['text']}")
        if ns.pause:
            view = pulses.set_status(
                cfg.db_dsn, current["id"], "paused", ns.reason or "paused in chat", actor=actor
            )
            receipts.append("paused")
        if ns.resume:
            view = pulses.set_status(cfg.db_dsn, current["id"], "active", actor=actor)
            receipts.append("resumed (it runs at the next tick)")
        if ns.run_now:
            view = pulses.request_run(cfg.db_dsn, current["id"], actor=actor)
            receipts.append("queued a run now; its result lands in this chat")
    except pulses.PulseError as exc:
        return fail(str(exc))
    if not receipts:
        print_out(f"Nothing to change. {_pulse_line(view)}")
        return 0
    print_out(
        f"Pulse {view['id']} ({view['name']}): " + "; ".join(receipts) + ". "
        "The user sees a card with Undo for changes. Now: " + _pulse_line(view)
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="recipes", description="Recipes and pulses.")
    parser.add_argument(
        "command",
        choices=["propose", "run", "pulse", "list", "show", "update", "feed", "mark", "subscribe"],
    )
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
    parser.add_argument("--when", default=None, choices=["new", "changed", "code", "llm"])
    parser.add_argument("--expr", default=None, help="pulse --when code: e.g. num(price) < 200")
    parser.add_argument("--criteria", default=None, help="pulse --when llm: what matters")
    parser.add_argument(
        "--interrupt",
        dest="interrupt",
        action="store_const",
        const=True,
        default=None,
        help="pulse: notify, not just inbox",
    )
    parser.add_argument(
        "--no-interrupt",
        dest="interrupt",
        action="store_const",
        const=False,
        help="update: stop notifying",
    )
    parser.add_argument("--pulse", default=None, help="show/update: pulse id")
    parser.add_argument("--pause", action="store_true", help="update: pause it")
    parser.add_argument("--resume", action="store_true", help="update: resume it")
    parser.add_argument("--run-now", action="store_true", help="update: run at the next tick")
    parser.add_argument("--reason", default=None, help="update --pause: why")
    parser.add_argument("--delete", action="store_true", help="update: delete it (needs --confirm)")
    parser.add_argument("--confirm", default=None, help="update --delete: the pulse id again")
    parser.add_argument(
        "--all", action="store_true", help="list: every pulse; mark: every current entry"
    )
    parser.add_argument(
        "--display", default=None, help="update: display spec JSON (title, link, columns…)"
    )
    parser.add_argument(
        "--status",
        default=None,
        choices=["current", "all", "unread", "alerted", "saved", "gone", "new"],
        help="feed: which entries",
    )
    parser.add_argument("--since", default=None, help="feed: 24h, 7d or an ISO time")
    parser.add_argument("--q", default=None, help="feed: text to look for")
    parser.add_argument("--limit", type=int, default=30, help="feed: how many")
    parser.add_argument("--json", action="store_true", help="feed: raw JSON entries")
    parser.add_argument("--keys", default=None, help="mark: entry keys, separated by |")
    parser.add_argument("--read", action="store_true", help="mark: read")
    parser.add_argument("--unread", action="store_true", help="mark: unread")
    parser.add_argument("--save", action="store_true", help="mark: save")
    parser.add_argument(
        "--as", dest="as_", default=None, choices=["read", "unread", "save", "unsave"]
    )
    parser.add_argument(
        "--board", default=None, help="subscribe: a board name instead of this chat"
    )
    parser.add_argument("--digest", action="store_true", help="subscribe: a daily digest")
    parser.add_argument("--react", action="store_true", help="subscribe: Pawn reads and reacts")
    parser.add_argument("--unsubscribe", action="store_true", help="subscribe: remove it")
    parser.add_argument(
        "--conversation", default=None, help="Set by Pawn: the chat this tool runs in"
    )
    parser.add_argument("--max-chars", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--config", default=None)
    ns = parser.parse_args(argv)
    try:
        cfg = load_agent_config(ns.config)
        handler = {
            "propose": _propose,
            "run": _run,
            "pulse": _pulse,
            "list": _list,
            "show": _show,
            "update": _update,
            "feed": _feed,
            "mark": _mark,
            "subscribe": _subscribe,
        }[ns.command]
        return handler(cfg, ns)
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc) or type(exc).__name__)


if __name__ == "__main__":
    raise SystemExit(main())
