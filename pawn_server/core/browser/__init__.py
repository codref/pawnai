"""Pawn's own browser: headless Chromium + OpenCode Browse on the server.

- :mod:`.paths` — where everything lives under ``browse.server.dir``.
- :mod:`.crx` — give the unpacked extension its Web Store id.
- :mod:`.install` — ``pawn-server browser setup`` (download, key, pair).
- :mod:`.runtime` — start/stop the relay and Chromium, call ``browse`` tools.
- :mod:`.commands` — run ``browse_*`` device commands, describe results.
- :mod:`.worker` — the ``browser`` worker inside ``pawn-server serve``.

See docs/BROWSE.md and docs/plans/BROWSE.md.
"""
