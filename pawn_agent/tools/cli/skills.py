"""Skills for the agent (docs/SKILLS.md).

Registered as CliTools whose argv fixes the first positional COMMAND:

- ``skill_propose`` (propose): write a draft skill under Skills/Proposals/ and
  an inbox item; the user approves it (chat card, Inbox, Settings → Skills).
  Nothing changes in the live skills before that. ``--conversation`` is set by
  Pawn so the card shows in this chat.
- ``skills_list`` (list): the user's skills, proposals waiting, and with
  ``--tools`` the tools a skill may use.
- ``skill_show`` (show): one skill's note (live and proposed).
"""

from __future__ import annotations

import argparse
from typing import Any

from pawn_agent.tools.cli._boot import fail, load_agent_config, print_out


def _split(raw: str) -> list[str]:
    return [p.strip() for p in (raw or "").replace(";", ",").split(",") if p.strip()]


def _propose(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415
    from pawn_agent.tools.cli._content import read_content_file  # noqa: PLC0415

    instructions = (
        read_content_file(ns.instructions_file) if ns.instructions_file else (ns.instructions or "")
    )
    if not instructions.strip():
        return fail("skill_propose needs --instructions-file @skill with a ```file skill block")
    try:
        out = sp.propose(
            cfg,
            name=ns.name or "",
            title=ns.title or "",
            description=ns.description or "",
            instructions=instructions,
            tools=_split(ns.tools),
            workflows=_split(ns.workflows),
            slash=ns.slash or "",
            auto_select=not ns.manual,
            voice=bool(ns.voice),
            reason=ns.reason or "",
            conversation=ns.conversation or "",
        )
    except sp.ProposalError as exc:
        return fail(f"{exc}. Fix it and call skill_propose again.")
    what = "a change to" if out["change"] else "a new"
    print_out(
        f"Proposed {what} skill {out['title']} ({' '.join(out['commands'])}). "
        f"It waits for the user's approval (the card in this chat, inbox item "
        f"{out['short_id'] or '-'}, or Settings → Skills). Do not claim it works yet; "
        "tell the user how to call it once approved."
    )
    return 0


def _list(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415
    from pawn_agent.core import user_skills as us  # noqa: PLC0415

    ov = us.overlay(cfg, force=True)
    lines = []
    if ov.entries:
        lines.append("User skills:")
        for e in ov.entries:
            tools = ", ".join(e.defn.tools) or "no tools"
            lines.append(
                f"- {e.defn.slug} [{e.status}] {' '.join(e.defn.commands)}: {e.defn.description} "
                f"(tools: {tools})"
            )
    else:
        lines.append("The user has no skills yet.")
    waiting = sp.pending(cfg)
    if waiting:
        lines.append("Proposals waiting for the user:")
        lines.extend(
            f"- {p['slug']} {' '.join(p['commands'])}: {p['description']}" for p in waiting
        )
    lines.append("Built-in skills (cannot be changed): " + ", ".join(us.builtin_skill_names()))
    if ns.tools:
        from pawn_agent.core.sallm_tools import build_pawn_clitools  # noqa: PLC0415

        lines.append("Tools a skill may list:")
        for name, tool in sorted(build_pawn_clitools().items()):
            summary = str(getattr(tool, "summary", "") or "").split(". ")[0]
            lines.append(f"- {name}: {summary[:160]}")
    print_out("\n".join(lines))
    return 0


def _show(cfg: Any, ns: argparse.Namespace) -> int:
    from pawn_agent.core import skill_proposals as sp  # noqa: PLC0415
    from pawn_agent.core import user_skills as us  # noqa: PLC0415

    slug = us.slugify(ns.name or "")
    if not slug:
        return fail("skill_show needs --name")
    entry = us.overlay(cfg, force=True).get(slug)
    proposal = sp.detail(cfg, slug)
    if entry is None and proposal is None:
        return fail(f"no skill or proposal named {slug!r}; see skills_list")
    parts = []
    if entry is not None:
        d = entry.defn
        parts.append(
            f"Skill {d.slug} [{entry.status}] {' '.join(d.commands)}\n"
            f"description: {d.description}\ntools: {', '.join(d.tools) or '-'}\n"
            f"auto_select: {entry.auto_select} · autonomy: {entry.autonomy}\n\n{d.instructions}"
        )
    if proposal is not None:
        parts.append(f"Pending proposal (diff against the live note):\n{proposal['diff']}")
    print_out("\n\n".join(parts))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="skills", description=__doc__)
    parser.add_argument("command", choices=["propose", "list", "show"])
    parser.add_argument("--name", default="", help="Skill name: a-z, 0-9, _")
    parser.add_argument("--title", default="", help="Display title")
    parser.add_argument(
        "--description", default="", help="When to use it (Pawn reads this to pick the skill)"
    )
    parser.add_argument(
        "--instructions-file",
        default="",
        help="@skill: a ```file skill block with the instructions",
    )
    parser.add_argument("--instructions", default="", help="Short one-line instructions")
    parser.add_argument("--tools", default="", help="Comma-separated tool names")
    parser.add_argument("--workflows", default="", help="Comma-separated browser workflow names")
    parser.add_argument("--slash", default="", help="Optional /alias")
    parser.add_argument(
        "--manual", action="store_true", help="Only by slash command; Pawn never picks it itself"
    )
    parser.add_argument("--voice", action="store_true", help="Offer it on the voice assistants")
    parser.add_argument("--reason", default="", help="One line: why this skill helps the user")
    parser.add_argument(
        "--tools-catalog",
        dest="tools_flag",
        action="store_true",
        help="list: include the tool catalog",
    )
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
            ns.tools = ns.tools_flag
            return _list(cfg, ns)
        return _show(cfg, ns)
    except Exception as exc:  # noqa: BLE001
        return fail(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
