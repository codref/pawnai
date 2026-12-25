"""Layout slips and stray links in the research briefs; the findings stay as written.

Usage: ``python demo/run.py python demo/tidy.py`` after the research job is done.
"""

from __future__ import annotations

import re

from pawn_agent.utils.config import load_config
from pawn_core.vault_config import vault_store_from_config

store = vault_store_from_config(load_config())
for item in store.list("Pawn/Reads/"):
    key = getattr(item, "key", item)
    if "What evidence would answer Can" in str(key):  # of a board that was started over
        store.delete(key)
        continue
    note = store.read(key)
    body = getattr(note, "content", note)
    # "## Summary — a whole paragraph": the paragraph belongs under the heading.
    fixed = re.sub(r"^## (Summary|Answer)\s*[—:-]+\s*(.{80,})$", r"## \1\n\n\2", body, flags=re.M)
    fixed = re.sub(r"^(## .*?)\s+—$", r"\1", fixed, flags=re.M)
    # A real shop with a similar name turned up in a search; it is not part of the story.
    fixed = re.sub(r"^- https://sprig-official\.com.*\n", "", fixed, flags=re.M)
    if "IP65" in str(key):  # searches of the board shift that ran at the same time
        fixed = re.sub(r"^- https://www\.google\.com/search\S*Kestrel\S*\n?", "", fixed, flags=re.M)
    if fixed != body:
        store.write(key, fixed)
        print("tidied", key)
