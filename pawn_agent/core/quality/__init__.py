"""Quality loop: evidence of agent turns, automatic checks, flags and issues (docs/QUALITY.md)."""

from __future__ import annotations

from typing import Optional

# A System chat (one per issue) has the id ``sys-{issue id}``. The prefix is
# enough to keep these chats out of lists, naming and learning without a lookup.
SYSTEM_PREFIX = "sys-"


def is_system_chat(chat_id: Optional[str]) -> bool:
    return (chat_id or "").startswith(SYSTEM_PREFIX)


def is_system_conversation(key: Optional[str]) -> bool:
    return (key or "").startswith(f"chat:{SYSTEM_PREFIX}")
