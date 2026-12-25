"""What the night and the morning do on a schedule, done now.

Usage: ``python demo/run.py python demo/night.py`` after ``pawn-server emergence night``.
"""

from __future__ import annotations

import asyncio
from datetime import date

from seed import sql
from pawn_agent.utils.config import load_config
from pawn_core.vault_config import vault_store_from_config
from pawn_server.core import library
from pawn_server.core.coworker_worker import run_briefing

cfg = load_config()
store = vault_store_from_config(cfg)
# The shift ran in the evening, so its questions are dated tomorrow.
sql("update em_provocations set day = :d where status = 'candidate'", d=date.today().isoformat())
# Articles that were first saved as an error page keep that name on their file.
with library._get_session(cfg.db_dsn) as db:
    for row in db.query(library.LibraryItem).filter(library.LibraryItem.note_path.like("%Error%")).all():
        library.rename_files(cfg, row, store)
        print(row.note_path)
    db.commit()
asyncio.run(run_briefing(cfg))
