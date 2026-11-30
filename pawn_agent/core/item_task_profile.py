"""Guided-task profile: a portal side chat that turns one item into a task.

Threaded like :class:`BoardProfile` (the ``voice=`` slot of
``run_agent_turn``). Every turn carries the item snapshot
(:func:`pawn_agent.core.coworker.tasks.item_snapshot`); the system fragment
names the item and the rule: ask briefly, commit only on the user's yes.
"""

from __future__ import annotations

from dataclasses import dataclass

from sallm import SkillRegistry

from pawn_agent.core.sallm_skills import build_pawn_skills
from pawn_agent.core.sallm_tools import build_pawn_clitools


@dataclass(frozen=True)
class ItemTaskProfile:
    item_id: str

    def fingerprint(self) -> tuple:
        return ("item_task", self.item_id)

    def system_extra(self) -> str:
        return "\n".join(
            [
                f"TASK MODE: this conversation turns coworker item `{self.item_id}` into a "
                "tracked task. Each user turn carries an Item section with its text, quote, "
                "source and linked subjects.",
                "- Use the item_task skill. Ask at most three short questions in one "
                "message, proposing an answer for each from the context.",
                f"- Commit with task_commit --item {self.item_id} only after the user agrees. "
                "Never claim a task exists before task_commit succeeded.",
                "- Keep every reply short.",
            ]
        )

    def skills(self) -> SkillRegistry:
        return build_pawn_skills()

    def tools(self) -> dict:
        return build_pawn_clitools()
