"""Browser workflows for the agent (docs/SKILLS.md, pawn_server/core/browser/workflows.py).

Registered as CliTools whose argv fixes the first positional COMMAND and
``--conversation KEY`` (the chat the agent runs in):

- ``workflow_propose`` (propose): save a workflow note (setup script + params,
  slots and run steps from a ```file spec block), dry-run it and ask the user
  to approve it. Nothing acts before that.
- ``workflows_list`` (list): workflows, their status, params and slots.
- ``workflow_run`` (run): one shot: setup with --param values, then the
  workflow's run steps. If they send something, the user confirms first
  (unless they set the workflow or its skill to act on its own).
- ``workflow_open`` / ``slot_write`` / ``slot_click`` / ``slot_read`` /
  ``workflow_close``: keep a tab open in this chat and work its named slots.
- ``page_agent_ask`` (ask): one question to a page agent (``kind:
  page_agent``, another assistant on a web page) in the tab this chat keeps
  for it; returns only the new answer, quoted as untrusted content.
  ``--run ID`` reads the answer of an ask the user approved later.
"""

from __future__ import annotations

import argparse
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _params(raw: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--param takes name=value, not {item!r}")
        out[key.strip()] = value
    return out


def _propose(cfg: Any, ns: argparse.Namespace) -> int:
    from urllib.parse import urlparse  # noqa: PLC0415

    import yaml  # noqa: PLC0415

    from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415
    from pawn_core.onion import with_scheme  # noqa: PLC0415
    from pawn_core.vault_config import vault_store_from_config  # noqa: PLC0415
    from pawn_server.core.browser import recipes, workflows  # noqa: PLC0415

    if not ns.name or not ns.start_url:
        return fail("workflow_propose needs --name and --start-url")
    if not ns.spec_file:
        return fail(
            "workflow_propose needs --spec-file @spec (a ```file spec block with params, slots, run)"
        )
    try:
        spec = yaml.safe_load(read_content_file(ns.spec_file)) or {}
    except yaml.YAMLError as exc:
        return fail(f"the spec block is not valid YAML: {exc}")
    if not isinstance(spec, dict):
        return fail("the spec block must be a mapping with params, slots and run")
    script = read_content_file(ns.script_file) if ns.script_file else "return {};"
    start_url = with_scheme(ns.start_url)
    host = urlparse(start_url).hostname or ""
    if not host:
        return fail("--start-url must be an http(s) URL")
    origins = [host] + [
        h.strip() for h in (ns.allow or "").split(",") if h.strip() and h.strip() != host
    ]
    slug = recipes.slugify(ns.name)
    kind = str(spec.get("kind") or "workflow")
    if kind not in recipes.WORKFLOW_KINDS:
        return fail("kind in the spec must be workflow or page_agent")
    try:
        fields = workflows.parse_workflow_fields(slug, spec)
        recipe = recipes.Recipe(
            slug=slug,
            name=ns.name.strip(),
            start_url=start_url,
            script=script.strip(),
            origins=origins,
            read_only=False,
            runs_on=ns.device or "",
            steps=ns.steps or "",
            kind=kind,
            **fields,
        )
        recipes.check_script(recipe.script)
    except recipes.RecipeError as exc:
        return fail(f"{exc}. Fix it and call workflow_propose again.")
    store = vault_store_from_config(cfg)
    key = recipes.save_recipe(cfg, store, recipe)
    out = [f"Saved workflow {slug} at {key} (hash {recipe.sha256[:12]})."]
    examples = {p["name"]: p.get("example") or "" for p in recipe.params if p.get("example")}
    try:
        view = workflows.request(
            cfg,
            "run",
            slug,
            params=examples,
            dry_run=True,
            device=ns.device or "",
            conversation=ns.conversation or "",
            store=store,
        )
        out.append(workflows.describe(view))
    except recipes.RecipeError as exc:
        out.append(f"Dry run skipped: {exc}.")
    item = workflows.proposal_item(cfg, recipe)
    out.append(
        "It cannot act until the user approves it"
        + (f" (inbox item {item['short_id']}" if item else " (")
        + ", or Settings → Skills → Workflows). Then it can be listed in a skill "
        "(skill_propose --workflows " + slug + ")."
    )
    print_out("\n".join(out))
    return 0


_SETUP_HINT = (
    "The user records workflows in the portal: Settings → Skills → Workflows "
    "(Watch me), then approves them"
)


def _recipe_fail(exc: Exception, slug: str) -> int:
    msg = str(exc)
    if msg.startswith("no recipe note"):
        return fail(
            f"workflow {slug} does not exist yet. {_SETUP_HINT}. Tell the user "
            "that and stop; do not reach the answer another way."
        )
    return fail(msg)


def _list(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core.browser import workflows  # noqa: PLC0415

    rows = workflows.list_workflows(cfg)
    if not rows:
        print_out(
            "No workflows yet. " + _SETUP_HINT + " (workflow_propose makes one, where "
            "this skill has it.)"
        )
        return 0
    lines = []
    for w in rows:
        if w.get("status") == "invalid":
            lines.append(f"- {w['slug']} [invalid]: {w['error']}")
            continue
        params = ", ".join(
            p["name"]
            + ("" if p["required"] else "?")
            + (f" ({p['description']})" if p["description"] else "")
            for p in w["params"]
        )
        slots = ", ".join(f"{k} ({v['role']})" for k, v in w["slots"].items())
        lines.append(
            f"- {w['slug']} [{w['status']}, {w['autonomy']}] {w['name']} on {', '.join(w['origins'])}\n"
            f"  params: {params or 'none'}\n  slots: {slots or 'none'}"
            + ("\n  run sends something" if w["acts"] else "")
            + (
                f"\n  ask it: page_agent_ask --workflow {w['slug']} --text '…'"
                if w.get("askable")
                else ""
            )
        )
    print_out("\n".join(lines))
    return 0


def _act(cfg: Any, ns: argparse.Namespace, op: str) -> int:
    from pawn_server.core.browser import recipes, workflows  # noqa: PLC0415

    if not ns.workflow:
        return fail(f"{ns.command} needs --workflow SLUG")
    try:
        text = ns.text
        if ns.text_file:
            from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415

            text = read_content_file(ns.text_file)
        view = workflows.request(
            cfg,
            op,
            ns.workflow,
            params=_params(ns.param),
            slot=ns.slot or "",
            text=text or "",
            submit=bool(ns.submit),
            mode=ns.mode or "",
            new=bool(ns.new),
            wait_ms=int(ns.wait_ms or 0),
            dry_run=bool(ns.dry_run),
            device=ns.device or "",
            conversation=ns.conversation or "",
        )
    except (recipes.RecipeError, ValueError) as exc:
        return _recipe_fail(exc, ns.workflow)
    print_out(workflows.describe(view, max_chars=int(ns.max_chars or 4000)))
    return 0 if view["status"] in ("ok", "awaiting_approval") else 1


def _ask(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_server.core.browser import recipes, workflows  # noqa: PLC0415

    if ns.run:
        view = workflows.get_run(cfg.db_dsn, ns.run)
        if view is None or view["op"] != "ask":
            return fail(f"no page agent question {ns.run}")
        if ns.conversation and view.get("conversation") not in (None, ns.conversation):
            return fail(f"question {ns.run} belongs to another chat")
        print_out(workflows.describe(view, max_chars=int(ns.max_chars or 8000)))
        return 0 if view["status"] in ("ok", "awaiting_approval", "running") else 1
    if not ns.workflow:
        return fail("page_agent_ask needs --workflow SLUG (workflows_list shows page agents)")
    text = ns.text
    if ns.text_file:
        from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415

        text = read_content_file(ns.text_file)
    try:
        view = workflows.request(
            cfg,
            "ask",
            ns.workflow,
            params=_params(ns.param),
            text=text or "",
            new_chat=bool(ns.new_chat),
            wait_ms=int(ns.wait_ms or 0),
            device=ns.device or "",
            conversation=ns.conversation or "",
        )
    except (recipes.RecipeError, ValueError) as exc:
        return _recipe_fail(exc, ns.workflow)
    print_out(workflows.describe(view, max_chars=int(ns.max_chars or 8000)))
    return 0 if view["status"] in ("ok", "awaiting_approval") else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="workflows", description=__doc__)
    parser.add_argument(
        "command",
        choices=["propose", "list", "run", "open", "write", "click", "read", "close", "ask"],
    )
    parser.add_argument("--workflow", default="", help="Workflow slug")
    parser.add_argument("--param", action="append", default=[], help="name=value (repeat)")
    parser.add_argument("--slot", default="", help="Slot name from the workflow")
    parser.add_argument("--text", default="", help="Text to write (short)")
    parser.add_argument("--text-file", default="", help="@text: a ```file text block for long text")
    parser.add_argument("--submit", action="store_true", help="write: press Enter after (sends)")
    parser.add_argument("--mode", default="", help="read: text | last | all | stable")
    parser.add_argument(
        "--new", action="store_true", help="read: wait for an element added since open"
    )
    parser.add_argument("--wait-ms", default="", help="read: how long to wait (ms)")
    parser.add_argument(
        "--dry-run", action="store_true", help="run/open: setup only, nothing written"
    )
    parser.add_argument("--max-chars", default="", help="read/ask: most characters to show")
    parser.add_argument(
        "--new-chat", action="store_true", help="ask: start a fresh thread (new_chat slot)"
    )
    parser.add_argument("--run", default="", help="ask: read the answer of an approved question")
    parser.add_argument("--device", default="", help="server | my-browser | a device name")
    # propose
    parser.add_argument("--name", default="", help="propose: workflow name")
    parser.add_argument("--start-url", default="", help="propose: where the tab opens")
    parser.add_argument("--allow", default="", help="propose: more hosts the tab may load")
    parser.add_argument("--steps", default="", help="propose: what it does, in plain words")
    parser.add_argument("--script-file", default="", help="propose: @setup ```file block (JS)")
    parser.add_argument("--spec-file", default="", help="propose: @spec ```file block (YAML)")
    parser.add_argument(
        "--conversation", default=None, help="Set by Pawn: the chat this tool runs in"
    )
    parser.add_argument("--config", default=None, help="Optional path to pawnai.yaml")
    ns = parser.parse_args(argv)
    try:
        cfg = load_agent_config(ns.config)
        if ns.command == "propose":
            return _propose(cfg, ns)
        if ns.command == "list":
            return _list(cfg, ns)
        if ns.command == "ask":
            return _ask(cfg, ns)
        return _act(cfg, ns, ns.command)
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
